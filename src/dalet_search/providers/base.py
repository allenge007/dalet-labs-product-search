"""Shared SearchProvider protocol, base provider class, and wall-bounded JSON HTTP transport."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import re
import socket
import threading
import time
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urljoin, urlparse

import httpx

from dalet_search.acquisition.http import (
    _abort_transport_connections,
    _isolate_request_client,
    _start_request_watchdog,
)
from dalet_search.models import SearchHit

_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)
DEFAULT_OPENAI_SEARCH_MODEL = "gpt-6-luna"
_TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
_TRANSIENT_NETWORK_ERRORS = (
    httpx.ConnectError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
)
_RETRY_BACKOFF_SECONDS = (0.8, 2.0)


@runtime_checkable
class SearchProvider(Protocol):
    """Protocol implemented by all live web search provider adapters."""

    name: str
    supports_semantic_intent: bool

    def search(
        self,
        sub_query: str,
        *,
        max_results: int = 10,
        timeout_s: float = 15.0,
    ) -> list[SearchHit]:
        """Run a live web search for `sub_query` and return ranked SearchHits."""


class DiscoveryProvider(ABC):
    """Pluggable live web search backend base class."""

    name: str
    supports_semantic_intent: bool = False

    @abstractmethod
    def search(
        self,
        sub_query: str,
        *,
        max_results: int = 10,
        timeout_s: float = 15.0,
    ) -> list[SearchHit]:
        """Run a live web search for `sub_query` and return ranked SearchHits."""


def _extract_urls_from_text(text: str) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for match in _URL_RE.findall(text or ""):
        cleaned = match.rstrip(".,;:)>]\"'")
        if cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def _extract_response_output_text(data: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        for content in item.get("content") or []:
            if isinstance(content, dict) and isinstance(content.get("text"), str):
                parts.append(content["text"])
    return "\n".join(parts).strip()


def _parse_json_object_from_text(text: str) -> dict[str, Any] | None:
    """Extract a JSON object from LLM text, tolerating optional markdown code fences."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass
    start = cleaned.find("{")
    if start == -1:
        return None
    try:
        parsed, _ = json.JSONDecoder().raw_decode(cleaned, start)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        return None


def _close_stream_socket(obj: Any) -> None:
    """Best-effort shutdown of an active httpx Response or Client network stream via SHUT_RDWR."""
    stream_obj: Any = getattr(obj, "stream", None)
    for _ in range(8):
        if stream_obj is None:
            break
        ns = getattr(stream_obj, "_network_stream", None)
        if ns is not None:
            sock = getattr(ns, "_sock", None)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except Exception:  # noqa: BLE001
                    pass
                return
            try:
                ns.close()
            except Exception:  # noqa: BLE001
                pass
            return
        for attr in ("_stream", "_httpcore_stream", "_connection"):
            if hasattr(stream_obj, attr):
                stream_obj = getattr(stream_obj, attr)
                break
        else:
            break
    try:
        obj.close()
    except Exception:  # noqa: BLE001
        pass


def _normalized_url_origin(url: str) -> tuple[str, str, int]:
    """Return normalized `(scheme, hostname, effective_port)` for credential-safe redirect checks."""
    p = urlparse(url)
    scheme = (p.scheme or "").lower()
    host = (p.hostname or "").lower()
    try:
        port = p.port
    except ValueError:
        return ("", "", -1)
    if port is None:
        port = 443 if scheme == "https" else (80 if scheme == "http" else -1)
    return (scheme, host, port)


def _post_json_with_wall_deadline(
    *,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    deadline: float,
    client: httpx.Client | None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """POST JSON enforcing a single hard monotonic wall-clock deadline across connect, handshake, headers, redirects, and body.

    Uses an exclusively owned single-request ephemeral transport per hop so cancelling or hitting
    the deadline aborts ONLY this request's socket (including stalled TLS handshakes), refuses
    cross-origin/downgraded redirects before opening a connection so credentials never leak, and
    confirms worker termination strictly within the remaining budget.
    """
    rem = deadline - time.monotonic()
    if rem <= 0.01 or (cancel_event is not None and cancel_event.is_set()):
        raise TimeoutError("Request exceeded hard wall-clock deadline.")

    teardown_margin = 0.04 if rem >= 0.30 else 0.0
    wait_cutoff = deadline - teardown_margin
    allow_redirects = client is None or bool(getattr(client, "follow_redirects", False))

    done = threading.Event()
    stop_flag = threading.Event()
    box: dict[str, Any] = {"data": None, "err": None}
    state_lock = threading.Lock()
    active_state: dict[str, Any] = {"transport": None, "is_ephemeral": False, "resp": None}

    def _run() -> None:
        current_url = url
        try:
            for hop in range(6):
                left_hop = deadline - time.monotonic()
                if (
                    left_hop <= 0.01
                    or stop_flag.is_set()
                    or (cancel_event is not None and cancel_event.is_set())
                ):
                    raise TimeoutError("Request exceeded hard wall-clock deadline.")
                req_client, req_tr, is_ephemeral = _isolate_request_client(
                    client, current_url, left_hop, follow_redirects=False
                )
                if req_client is None:
                    raise ValueError("Unable to isolate HTTP transport for wall-bounded POST.")
                with state_lock:
                    active_state["transport"] = req_tr
                    active_state["is_ephemeral"] = is_ephemeral
                    active_state["resp"] = None
                try:
                    if stop_flag.is_set() or (cancel_event is not None and cancel_event.is_set()):
                        raise TimeoutError("Request exceeded hard wall-clock deadline.")
                    with req_client.stream(
                        "POST",
                        current_url,
                        json=payload,
                        headers=headers,
                        timeout=max(0.05, left_hop),
                        follow_redirects=False,
                    ) as resp:
                        with state_lock:
                            active_state["resp"] = resp
                        if (
                            stop_flag.is_set()
                            or time.monotonic() >= deadline
                            or (cancel_event is not None and cancel_event.is_set())
                        ):
                            raise TimeoutError("Request exceeded hard wall-clock deadline.")
                        if allow_redirects and resp.status_code in {307, 308}:
                            location = resp.headers.get("location")
                            if not location or hop >= 5:
                                resp.raise_for_status()
                            next_url = urljoin(current_url, location.strip())
                            if _normalized_url_origin(next_url) != _normalized_url_origin(current_url):
                                raise ValueError(
                                    "Refusing cross-origin or scheme-changing redirect for credentialed API POST."
                                )
                            current_url = next_url
                            continue
                        resp.raise_for_status()
                        buf = bytearray()
                        for chunk in resp.iter_bytes():
                            if (
                                stop_flag.is_set()
                                or time.monotonic() >= deadline
                                or (cancel_event is not None and cancel_event.is_set())
                            ):
                                raise TimeoutError("Request exceeded hard wall-clock deadline.")
                            buf.extend(chunk)
                        box["data"] = json.loads(bytes(buf).decode("utf-8"))
                        return
                finally:
                    with state_lock:
                        if active_state["transport"] is req_tr:
                            active_state["transport"] = None
                            active_state["is_ephemeral"] = False
                            active_state["resp"] = None
                    if is_ephemeral:
                        try:
                            req_client.close()
                        except Exception:  # noqa: BLE001
                            pass
            raise ValueError("Too many redirects during API POST.")
        except Exception as exc:  # noqa: BLE001
            box["err"] = exc
        finally:
            done.set()

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    while not done.is_set():
        left = wait_cutoff - time.monotonic()
        cancelled = cancel_event is not None and cancel_event.is_set()
        if left <= 0 or cancelled:
            stop_flag.set()
            # Abort ONLY the active exclusively owned ephemeral transport (including pending TLS handshake)
            # and bound join strictly inside remaining budget.
            join_deadline = (
                min(deadline, time.monotonic() + 0.08)
                if cancelled
                else deadline
            )
            while th.is_alive():
                with state_lock:
                    cur_tr = active_state["transport"]
                    cur_eph = bool(active_state["is_ephemeral"])
                    cur_resp = active_state["resp"]
                if cur_eph and cur_tr is not None:
                    _abort_transport_connections(cur_tr)
                if cur_resp is not None:
                    _close_stream_socket(cur_resp)
                rem_join = join_deadline - time.monotonic()
                if rem_join <= 0.002:
                    break
                if not cur_eph and cur_tr is not None and getattr(cur_tr, "_pool", None) is None:
                    # Pure MockTransport callback cannot be interrupted by socket shutdown.
                    th.join(timeout=min(0.01, rem_join))
                    break
                th.join(timeout=min(0.012, rem_join))
            raise TimeoutError("Request exceeded hard wall-clock deadline.")
        done.wait(timeout=min(0.015, left))

    if box["err"] is not None:
        raise box["err"]
    if not isinstance(box["data"], dict):
        raise ValueError("Response did not return a JSON object.")
    return box["data"]


def _post_json(
    url: str,
    payload: dict,
    headers: dict[str, str],
    timeout_s: float,
    client: httpx.Client | None,
    *,
    cancel_event: threading.Event | None = None,
) -> tuple[dict, int]:
    """POST JSON with bounded exponential backoff retry on transient 429/5xx/network errors.

    Fast HTTP 429/5xx errors retry up to 2 times (0.8s, 2.0s); full socket timeouts retry
    at most once so a stalled sub-query cannot burn 75s+ of wall-clock latency.
    Respects `cancel_event` before every attempt and during retry backoff so zero new HTTP
    requests fire after cooperative cancellation.
    """
    last_exc: Exception | None = None
    max_attempts = 1 + len(_RETRY_BACKOFF_SECONDS)
    timeout_retries = 0

    def _wait_retry(delay: float) -> bool:
        """Sleep up to `delay`; return False immediately if cancelled."""
        if cancel_event is None:
            time.sleep(delay)
            return True
        if cancel_event.is_set():
            return False
        return not cancel_event.wait(delay)

    allow_redirects = client is None or bool(getattr(client, "follow_redirects", False))

    for attempt in range(max_attempts):
        if cancel_event is not None and cancel_event.is_set():
            raise httpx.ReadTimeout("Discovery request cancelled before attempt.")
        attempt_deadline = time.monotonic() + max(0.05, float(timeout_s))
        try:
            current_url = url
            resp: httpx.Response | None = None
            for hop in range(6):
                rem_hop = attempt_deadline - time.monotonic()
                if rem_hop <= 0.01:
                    raise httpx.ReadTimeout("Discovery request exceeded timeout.")
                if cancel_event is not None and cancel_event.is_set():
                    raise httpx.ReadTimeout("Discovery request cancelled.")
                req_client, req_tr, is_ephemeral = _isolate_request_client(
                    client, current_url, rem_hop, follow_redirects=False
                )
                if req_client is None:
                    req_client = client
                _, stop_watchdog = (
                    _start_request_watchdog(
                        transport=req_tr,
                        deadline=attempt_deadline,
                        cancel_event=cancel_event,
                    )
                    if (cancel_event is not None and is_ephemeral)
                    else (None, lambda: None)
                )
                try:
                    assert req_client is not None
                    resp = req_client.post(
                        current_url,
                        json=payload,
                        headers=headers,
                        timeout=rem_hop,
                        follow_redirects=False,
                    )
                finally:
                    stop_watchdog()
                    if is_ephemeral and req_client is not None:
                        try:
                            req_client.close()
                        except Exception:  # noqa: BLE001
                            pass
                if resp.status_code in {307, 308}:
                    location = resp.headers.get("location")
                    if not allow_redirects or not location or hop >= 5:
                        break
                    next_url = urljoin(current_url, location.strip())
                    if _normalized_url_origin(next_url) != _normalized_url_origin(current_url):
                        raise ValueError(
                            "Refusing cross-origin or scheme-changing redirect for credentialed discovery POST."
                        )
                    current_url = next_url
                    continue
                break
            assert resp is not None
            resp.raise_for_status()
            return resp.json(), resp.status_code
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            if (
                exc.response.status_code in _TRANSIENT_HTTP_STATUSES
                and attempt < len(_RETRY_BACKOFF_SECONDS)
                and _wait_retry(_RETRY_BACKOFF_SECONDS[attempt])
            ):
                continue
            raise
        except httpx.TimeoutException as exc:
            last_exc = exc
            if (
                timeout_retries < 1
                and attempt < len(_RETRY_BACKOFF_SECONDS)
                and _wait_retry(_RETRY_BACKOFF_SECONDS[attempt])
            ):
                timeout_retries += 1
                continue
            raise
        except _TRANSIENT_NETWORK_ERRORS as exc:
            last_exc = exc
            if attempt < len(_RETRY_BACKOFF_SECONDS) and _wait_retry(
                _RETRY_BACKOFF_SECONDS[attempt]
            ):
                continue
            raise
    assert last_exc is not None
    raise last_exc
