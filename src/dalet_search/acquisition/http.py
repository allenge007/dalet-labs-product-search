"""Stage 2 — Isolated HTTP & Security Boundary (anti-SSRF, IP pinning, RFC 6265 cookies, robots.txt).

Hard rules:
- Pure HTTP via `httpx` with a SINGLE monotonic per-site deadline across robots.txt,
  HTML, redirects, `.js`, and `.json`.
- Default-on fail-closed anti-SSRF guard (`enforce_ssrf=True`): `trust_env=False`, refuses
  unpinned proxy transports, enforces `http`/`https`, ports `80`/`443`, global public IPs
  (including IPv4-mapped IPv6), IP pinning on direct connections, and canonical-hostname
  RFC 6265 cookie matching on every hop.
- Manual redirect stepping (`follow_redirects=False`) enforcing `robots.txt` on EVERY hop.
- Zero anti-bot / CAPTCHA bypass; HTTP 403/429/CAPTCHA/timeout -> skip immediately.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import ipaddress
import re
import socket
import ssl
import threading
import time
from typing import Any, Callable
from urllib.parse import urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import httpcore
import httpx

from dalet_search.models import (
    ALLOWED_IMAGE_MIME_TYPES,
    MAX_RERANK_IMAGE_BYTES,
    CandidateSkipError,
    detect_image_mime,
    utc_now_iso,
)

_ORIG_GETADDRINFO = socket.getaddrinfo
USER_AGENT = f"python-httpx/{httpx.__version__}"
MAX_REDIRECTS = 5

_BOT_CHALLENGE_PATTERNS = (
    re.compile(r"cf-challenge|challenge-platform|just a moment\.\.\.", re.IGNORECASE),
    re.compile(r"verify you are human|are you a robot|enable javascript and cookies", re.IGNORECASE),
    re.compile(r"px-captcha|perimeterx|datadome|arkoselabs", re.IGNORECASE),
)

_SHOPIFY_HANDLE_RE = re.compile(r"/products/([^/?#]+)")


@dataclass(frozen=True)
class SnapshotBundle:
    """Single-snapshot acquisition payload with cryptographic digest and UTC observation time."""

    requested_url: str
    final_url: str
    http_status: int
    observed_at: str
    snapshot_sha256: str
    html_text: str
    shopify_js: dict[str, Any] | None = None
    shopify_js_url: str | None = None
    shopify_json: dict[str, Any] | None = None
    shopify_json_url: str | None = None


def compute_snapshot_sha256(
    html_bytes: bytes,
    shopify_js_bytes: bytes | None = None,
    shopify_json_bytes: bytes | None = None,
) -> str:
    h = hashlib.sha256()
    h.update(html_bytes)
    if shopify_js_bytes is not None:
        h.update(b"\n--DALET-SHOPIFY-JS--\n")
        h.update(shopify_js_bytes)
    if shopify_json_bytes is not None:
        h.update(b"\n--DALET-SHOPIFY-JSON--\n")
        h.update(shopify_json_bytes)
    return h.hexdigest()


def _shutdown_raw_socket(sock: Any) -> bool:
    """Force-shutdown a Python socket/SSLSocket via SHUT_RDWR without closing the fd from another thread.

    Calling close() concurrently from a watchdog thread on BSD/macOS races with poll() in the
    owning reader thread and can swallow POLLHUP; SHUT_RDWR alone wakes poll()/recv()/do_handshake()
    deterministically in <2ms while the owning thread closes the socket in its finally block.
    """
    if sock is None:
        return False
    try:
        sock.shutdown(socket.SHUT_RDWR)
        return True
    except Exception:  # noqa: BLE001
        return False


class _AbortableNetworkStream:
    """Thin httpcore NetworkStream wrapper tracking active plain/TLS sockets for pre-header & handshake abort."""

    def __init__(self, inner: Any, backend: "_AbortableNetworkBackend") -> None:
        self._inner = inner
        self._backend = backend
        self._lock = threading.Lock()
        self._active_sock: Any = getattr(inner, "_sock", None)
        self._aborted = False

    @property
    def _sock(self) -> Any:
        return self._active_sock

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return self._inner.read(max_bytes, timeout=timeout)

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self._inner.write(buffer, timeout=timeout)

    def close(self) -> None:
        self._inner.close()

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)

    def start_tls(
        self,
        ssl_context: Any,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> Any:
        if self._aborted or self._backend.is_aborted():
            self.abort()
            raise httpcore.ConnectError("Operation cancelled before TLS handshake.")
        raw_sock = getattr(self._inner, "_sock", None)
        if isinstance(raw_sock, socket.socket) and not isinstance(raw_sock, ssl.SSLSocket):
            try:
                raw_sock.settimeout(timeout)
                ssl_sock = ssl_context.wrap_socket(
                    raw_sock,
                    server_hostname=server_hostname,
                    do_handshake_on_connect=False,
                )
            except Exception as exc:  # noqa: BLE001
                self.close()
                raise httpcore.ConnectError(exc) from exc
            with self._lock:
                self._active_sock = ssl_sock
                aborted = self._aborted or self._backend.is_aborted()
            if aborted:
                self.abort()
                raise httpcore.ConnectError("Operation cancelled during TLS handshake.")
            try:
                ssl_sock.do_handshake()
            except socket.timeout as exc:
                _shutdown_raw_socket(ssl_sock)
                raise httpcore.ConnectTimeout(exc) from exc
            except OSError as exc:
                _shutdown_raw_socket(ssl_sock)
                raise httpcore.ConnectError(exc) from exc
            from httpcore._backends.sync import SyncStream

            return self._backend.track_stream(SyncStream(ssl_sock))
        upgraded = self._inner.start_tls(
            ssl_context, server_hostname=server_hostname, timeout=timeout
        )
        return self._backend.track_stream(upgraded)

    def abort(self) -> bool:
        with self._lock:
            self._aborted = True
            sock = self._active_sock
        if sock is not None:
            return _shutdown_raw_socket(sock)
        try:
            self._inner.close()
            return True
        except Exception:  # noqa: BLE001
            return False


class _AbortableNetworkBackend:
    """Per-operation httpcore NetworkBackend wrapper isolating socket abort to this request ONLY."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self._aborted = False
        self._streams: list[_AbortableNetworkStream] = []

    def is_aborted(self) -> bool:
        with self._lock:
            return self._aborted

    def track_stream(self, stream: Any) -> _AbortableNetworkStream:
        wrapped = (
            stream
            if isinstance(stream, _AbortableNetworkStream)
            else _AbortableNetworkStream(stream, self)
        )
        with self._lock:
            self._streams.append(wrapped)
            already_aborted = self._aborted
        if already_aborted:
            wrapped.abort()
            raise httpcore.ConnectError("Operation cancelled.")
        return wrapped

    def connect_tcp(self, host: str, port: int, *args: Any, **kwargs: Any) -> Any:
        if self.is_aborted():
            raise httpcore.ConnectError("Operation cancelled before TCP connect.")
        stream = self._inner.connect_tcp(host, port, *args, **kwargs)
        return self.track_stream(stream)

    def connect_unix_socket(self, path: str, *args: Any, **kwargs: Any) -> Any:
        if self.is_aborted():
            raise httpcore.ConnectError("Operation cancelled before unix connect.")
        stream = self._inner.connect_unix_socket(path, *args, **kwargs)
        return self.track_stream(stream)

    def sleep(self, seconds: float) -> None:
        self._inner.sleep(seconds)

    def abort(self) -> bool:
        with self._lock:
            self._aborted = True
            streams = list(self._streams)
        aborted = False
        for stream in streams:
            if stream.abort():
                aborted = True
        return aborted


def _abort_httpcore_connection(conn: Any) -> bool:
    """Force-shutdown the underlying TCP socket of an httpcore connection to unblock header/body reads."""
    inner = getattr(conn, "_connection", None) or conn
    ns = getattr(inner, "_network_stream", None)
    if ns is not None:
        if isinstance(ns, _AbortableNetworkStream):
            return ns.abort()
        sock = getattr(ns, "_sock", None)
        if sock is not None:
            return _shutdown_raw_socket(sock)
        try:
            ns.close()
            return True
        except Exception:  # noqa: BLE001
            pass
    return False


def _abort_transport_connections(transport: Any) -> bool:
    """Abort active sockets (including in-progress TLS handshakes) on an exclusively owned ephemeral transport."""
    pool = getattr(transport, "_pool", None)
    if pool is None:
        return False
    aborted = False
    backend = getattr(pool, "_network_backend", None)
    if isinstance(backend, _AbortableNetworkBackend):
        if backend.abort():
            aborted = True
    try:
        conns = list(getattr(pool, "_connections", ()))
    except Exception:  # noqa: BLE001
        conns = []
    for conn in conns:
        if _abort_httpcore_connection(conn):
            aborted = True
    return aborted


def _clone_isolated_transport(eff_transport: Any) -> Any | None:
    """Clone an HTTPTransport (including subclasses) onto a fresh unpooled httpcore ConnectionPool.

    Preserves custom subclass `handle_request` routing, `_network_backend`, SSL context, and
    proxy attributes while wrapping the network backend in a per-operation `_AbortableNetworkBackend`
    so exclusive socket/handshake abort NEVER affects unrelated concurrent requests.
    """
    if not isinstance(eff_transport, httpx.HTTPTransport):
        return None
    src_pool = getattr(eff_transport, "_pool", None)
    if not isinstance(src_pool, httpcore.ConnectionPool):
        return None

    from httpcore._backends.sync import SyncBackend

    raw_backend = getattr(src_pool, "_network_backend", None) or SyncBackend()
    abortable_backend = _AbortableNetworkBackend(raw_backend)

    if type(src_pool) is httpcore.ConnectionPool:
        new_pool: httpcore.ConnectionPool = httpcore.ConnectionPool(
            ssl_context=getattr(src_pool, "_ssl_context", None),
            max_connections=1,
            max_keepalive_connections=0,
            http1=bool(getattr(src_pool, "_http1", True)),
            http2=bool(getattr(src_pool, "_http2", False)),
            uds=getattr(src_pool, "_uds", None),
            local_address=getattr(src_pool, "_local_address", None),
            socket_options=getattr(src_pool, "_socket_options", None),
            network_backend=abortable_backend,
        )
    else:
        # Subclass pool (e.g. HTTPProxy / SOCKSProxy / custom ConnectionPool): shallow-clone with empty state.
        new_pool = copy.copy(src_pool)
        new_pool._connections = []
        new_pool._requests = []
        new_pool._max_connections = 1
        new_pool._max_keepalive_connections = 0
        new_pool._network_backend = abortable_backend
        lock_obj = getattr(src_pool, "_optional_thread_lock", None)
        if lock_obj is not None:
            new_pool._optional_thread_lock = type(lock_obj)()

    ephemeral_tr = copy.copy(eff_transport)
    ephemeral_tr._pool = new_pool
    return ephemeral_tr


def _filter_cookies_for_url(
    session_cookies: httpx.Cookies | None,
    url: str,
) -> httpx.Cookies | None:
    """Return a per-hop cookie jar enforcing RFC 6265 exact host-only matching & Secure scoping.

    - Host-only cookies (`not ck.domain_specified`, i.e., Set-Cookie without a Domain attribute)
      are supplied ONLY when the request's canonical hostname equals the cookie's exact setting host
      (never leaking to child subdomains like `tenant.<origin>`).
    - Explicit Domain cookies (`ck.domain_specified`) follow standard domain/subdomain matching.
    - `Secure` cookies are supplied ONLY over `https://`.
    """
    if session_cookies is None:
        return None
    parsed = urlparse(url)
    req_scheme = (parsed.scheme or "").lower()
    req_host = (parsed.hostname or "").lower().rstrip(".")
    if not req_host:
        return httpx.Cookies()
    filtered = httpx.Cookies()
    for ck in session_cookies.jar:
        if ck.secure and req_scheme != "https":
            continue
        ck_dom = (ck.domain or "").lower().lstrip(".").rstrip(".")
        if not ck_dom:
            continue
        if not ck.domain_specified:
            if req_host != ck_dom:
                continue
        else:
            if req_host != ck_dom and not req_host.endswith("." + ck_dom):
                continue
        filtered.jar.set_cookie(copy.copy(ck))
    return filtered


def _build_cookie_header_for_url(
    session_cookies: httpx.Cookies | None,
    url: str,
) -> str | None:
    """Compute exact RFC 6265 Cookie header against the canonical hostname URL (host-only, Domain, Path, Secure)."""
    hop_cookies = _filter_cookies_for_url(session_cookies, url)
    if hop_cookies is None or not len(hop_cookies.jar):
        return None
    probe_req = httpx.Request("GET", url)
    hop_cookies.set_cookie_header(probe_req)
    return probe_req.headers.get("cookie")


def _is_proxy_transport(transport: Any) -> bool:
    """Return True if transport routes through an HTTP/SOCKS proxy whose egress IP cannot be pinned."""
    pool = getattr(transport, "_pool", None)
    if pool is None:
        return False
    proxy_types = tuple(
        t for t in (getattr(httpcore, "HTTPProxy", None), getattr(httpcore, "SOCKSProxy", None)) if t is not None
    )
    return bool(proxy_types) and isinstance(pool, proxy_types)


def _isolate_request_client(
    base_client: httpx.Client | None,
    url: str,
    timeout_s: float,
    *,
    follow_redirects: bool = False,
    cookies: httpx.Cookies | None = None,
) -> tuple[httpx.Client | None, Any, bool]:
    """Return `(req_client, req_transport, is_ephemeral)` for a single isolated HTTP request.

    - If `base_client` is None: builds a fresh unpooled owned `httpx.Client` with abortable backend (`is_ephemeral=True`).
    - If `eff_tr` for `url` is `MockTransport`: returns `(base_client, eff_tr, False)`.
    - If `eff_tr` is an `HTTPTransport` (or subclass) backed by `httpcore.ConnectionPool`:
      clones `eff_tr` onto an exclusive 1-connection pool (`is_ephemeral=True`) preserving
      subclass `handle_request`, `_network_backend`, SSL context, headers, `event_hooks`, and optional `cookies`.
    - Otherwise returns `(None, eff_tr, False)` so callers needing strict isolation can fail closed.
    """
    if base_client is None:
        from httpcore._backends.sync import SyncBackend

        ephemeral_tr = httpx.HTTPTransport(
            trust_env=False,
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=0),
        )
        ephemeral_tr._pool._network_backend = _AbortableNetworkBackend(
            getattr(ephemeral_tr._pool, "_network_backend", None) or SyncBackend()
        )
        req_client = httpx.Client(
            transport=ephemeral_tr,
            timeout=httpx.Timeout(max(0.05, timeout_s)),
            follow_redirects=follow_redirects,
            trust_env=False,
            cookies=cookies,
        )
        return req_client, ephemeral_tr, True

    try:
        eff_tr = base_client._transport_for_url(httpx.URL(url))
    except Exception:  # noqa: BLE001
        eff_tr = getattr(base_client, "_transport", None)

    if isinstance(eff_tr, httpx.MockTransport):
        return base_client, eff_tr, False

    ephemeral_tr = _clone_isolated_transport(eff_tr)
    if ephemeral_tr is None:
        return None, eff_tr, False

    req_client = httpx.Client(
        transport=ephemeral_tr,
        timeout=httpx.Timeout(max(0.05, timeout_s)),
        follow_redirects=follow_redirects,
        trust_env=False,
        headers=dict(base_client.headers),
        event_hooks={k: list(v) for k, v in base_client.event_hooks.items()},
        cookies=cookies,
    )
    return req_client, ephemeral_tr, True


def _start_request_watchdog(
    *,
    transport: Any,
    deadline: float,
    cancel_event: threading.Event | None = None,
) -> tuple[threading.Event, Any]:
    """Arm a pre-header/handshake deadline/cancel watchdog for an exclusively owned ephemeral transport.

    Returns `(aborted_event, stop_callable)`. No thread is spawned for MockTransport.
    """
    aborted = threading.Event()
    if getattr(transport, "_pool", None) is None:
        return aborted, (lambda: None)

    done = threading.Event()

    def _trigger_abort() -> None:
        aborted.set()
        for _ in range(10):
            _abort_transport_connections(transport)
            if done.is_set():
                return
            done.wait(0.01)

    def _watch() -> None:
        while not done.is_set():
            if cancel_event is not None and cancel_event.is_set():
                _trigger_abort()
                return
            left = deadline - time.monotonic()
            if left <= 0.015:
                _trigger_abort()
                return
            done.wait(timeout=min(0.015, left))

    th = threading.Thread(target=_watch, daemon=True)
    th.start()

    def _stop() -> None:
        done.set()

    return aborted, _stop


def _close_response_transport(resp: httpx.Response) -> bool:
    """Force-shutdown the underlying socket/network stream of an active httpx response on deadline."""
    obj: Any = getattr(resp, "stream", None)
    for _ in range(8):
        if obj is None:
            break
        ns = getattr(obj, "_network_stream", None)
        if ns is not None:
            if isinstance(ns, _AbortableNetworkStream):
                return ns.abort()
            sock = getattr(ns, "_sock", None)
            if sock is not None:
                return _shutdown_raw_socket(sock)
            try:
                ns.close()
                return True
            except Exception:  # noqa: BLE001
                return False
        for attr in ("_stream", "_httpcore_stream", "_connection"):
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
                break
        else:
            break
    try:
        resp.close()
    except Exception:  # noqa: BLE001
        pass
    return False


def _read_stream_bytes_bounded(
    resp: httpx.Response,
    *,
    deadline: float,
    max_bytes: int,
    cancel_event: threading.Event | None = None,
) -> tuple[bytes | None, bool, bool, Exception | None]:
    """Read response bytes strictly within `deadline` and `max_bytes`.

    Returns `(raw_bytes_or_None, timed_out_or_cancelled, exceeded_max_bytes, transport_exc)`.
    Never silently truncates: exceeding `max_bytes` sets `exceeded_max_bytes=True` and stops reading.
    """
    rem = deadline - time.monotonic()
    if rem <= 0.005 or (cancel_event is not None and cancel_event.is_set()):
        _close_response_transport(resp)
        return None, True, False, None

    stop_flag = threading.Event()
    done = threading.Event()
    box: dict[str, Any] = {"data": None, "exceeded": False, "err": None}

    def _reader() -> None:
        buf = bytearray()
        try:
            for chunk in resp.iter_bytes():
                if (
                    stop_flag.is_set()
                    or time.monotonic() >= deadline
                    or (cancel_event is not None and cancel_event.is_set())
                ):
                    return
                if len(buf) + len(chunk) > max_bytes:
                    box["exceeded"] = True
                    return
                buf.extend(chunk)
            if not stop_flag.is_set():
                box["data"] = bytes(buf)
        except Exception as exc:  # noqa: BLE001
            if not stop_flag.is_set():
                box["err"] = exc
        finally:
            done.set()

    th = threading.Thread(target=_reader, daemon=True)
    th.start()
    while not done.is_set():
        left = deadline - time.monotonic()
        if left <= 0.015 or (cancel_event is not None and cancel_event.is_set()):
            stop_flag.set()
            had_socket = _close_response_transport(resp)
            if had_socket:
                th.join(timeout=0.02)
            return None, True, False, None
        done.wait(timeout=min(0.02, left))

    if box["exceeded"]:
        return None, False, True, None
    if box["err"] is not None:
        return None, False, False, box["err"]
    return box["data"], False, False, None


class LiveHttpFetcher:
    """Polite single-snapshot live HTTP fetcher with monotonic deadline, anti-SSRF guard & per-hop robots.txt."""

    def __init__(
        self,
        *,
        timeout_s: float = 15.0,
        respect_robots: bool = True,
        client: httpx.Client | None = None,
        enforce_ssrf: bool = True,
        ip_resolver: Callable[[str, int], list[str]] | None = None,
        allow_nonstandard_ports: bool = False,
    ) -> None:
        self.timeout_s = timeout_s
        self.respect_robots = respect_robots
        self.enforce_ssrf = enforce_ssrf
        self._ip_resolver = ip_resolver
        self._allow_nonstandard_ports = bool(allow_nonstandard_ports)
        self._external_client = client
        self.supports_concurrency = client is None
        self._robots_cache: dict[str, RobotFileParser | None] = {}
        self._robots_url_cache: dict[tuple[str, str, int, str, str, str], RobotFileParser | None] = {}
        self._robots_lock = threading.Lock()
        self._origin_locks: dict[str, threading.Lock] = {}
        self._origin_locks_guard = threading.Lock()

    def _get_client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        return httpx.Client(
            timeout=httpx.Timeout(self.timeout_s),
            follow_redirects=False,
            trust_env=not self.enforce_ssrf,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )

    def _remaining_timeout(self, deadline: float, context: str) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise CandidateSkipError(
                "http_timeout",
                f"Per-site deadline ({self.timeout_s}s) exceeded during {context}.",
            )
        return remaining

    def _normalize_origin(self, url: str) -> tuple[str, str, int]:
        parsed = urlparse(url)
        scheme = (parsed.scheme or "http").lower()
        hostname = (parsed.hostname or "").lower()
        try:
            port = parsed.port
        except ValueError as exc:
            raise CandidateSkipError("invalid_url", f"Invalid URL port in {url}: {exc}") from exc
        if port is None:
            port = 443 if scheme == "https" else 80
        return (scheme, hostname, port)

    def _origin_key(self, url: str) -> str:
        scheme, hostname, port = self._normalize_origin(url)
        host_fmt = f"[{hostname}]" if ":" in hostname else hostname
        default_port = 443 if scheme == "https" else 80
        if port == default_port:
            return f"{scheme}://{host_fmt}"
        return f"{scheme}://{host_fmt}:{port}"

    def _effective_transport_for_url(self, client: httpx.Client, url: str) -> Any:
        """Select the exact httpx transport that will handle `url` (respecting mounts)."""
        try:
            return client._transport_for_url(httpx.URL(url))
        except Exception:  # noqa: BLE001
            return getattr(client, "_transport", None)

    @staticmethod
    def _is_in_memory_mock_transport(transport: Any) -> bool:
        if isinstance(transport, httpx.MockTransport):
            return True
        return (
            isinstance(transport, httpx.HTTPTransport)
            and type(transport) is not httpx.HTTPTransport
            and type(transport).handle_request is not httpx.HTTPTransport.handle_request
        )

    def _should_pin_transport(self, transport: Any) -> bool:
        """Pin peer IP on all direct network transports (non-MockTransport, non-None)."""
        if isinstance(transport, httpx.MockTransport) or transport is None:
            return False
        return True

    def _pin_url_to_ip(
        self,
        url: str,
        pinned_ip: str,
        hostname: str,
        port: int,
        *,
        close_connection: bool = True,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Build a peer-pinned URL + ASCII Host header + TLS SNI hostname for real connections."""
        parsed = urlparse(url)
        scheme = (parsed.scheme or "https").lower()
        default_port = 443 if scheme == "https" else 80
        ip_fmt = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
        pinned_netloc = f"{ip_fmt}:{port}"
        pinned_url = urlunparse(
            (scheme, pinned_netloc, parsed.path or "/", parsed.params, parsed.query, "")
        )
        try:
            ascii_host = hostname.encode("idna").decode("ascii")
        except UnicodeError:
            ascii_host = hostname
        host_fmt = f"[{ascii_host}]" if ":" in ascii_host else ascii_host
        host_header = host_fmt if port == default_port else f"{host_fmt}:{port}"
        headers: dict[str, str] = {"Host": host_header}
        if close_connection:
            # Prevent same-IP multi-host TLS/keep-alive pool reuse across distinct virtual hosts.
            headers["Connection"] = "close"
        extensions: dict[str, Any] = {"sni_hostname": ascii_host} if scheme == "https" else {}
        return pinned_url, headers, extensions

    def _check_cancelled(self, cancel_event: threading.Event | None, context: str) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise CandidateSkipError(
                "cancelled_grace_expired",
                f"Cancelled during {context} after grace window expired.",
            )

    def _acquire_origin_lock(self, origin: str, deadline: float) -> threading.Lock:
        with self._origin_locks_guard:
            lock = self._origin_locks.get(origin)
            if lock is None:
                lock = threading.Lock()
                self._origin_locks[origin] = lock
        rem = self._remaining_timeout(deadline, f"waiting for origin lock on {origin}")
        if not lock.acquire(timeout=rem):
            raise CandidateSkipError(
                "http_timeout",
                f"Per-site deadline ({self.timeout_s}s) exceeded waiting for origin lock on {origin}.",
            )
        return lock

    def _store_robots_cache(
        self,
        origin: str,
        parser: RobotFileParser | None,
        *,
        should_cache: bool,
    ) -> RobotFileParser | None:
        with self._robots_lock:
            existing = self._robots_cache.get(origin)
            # Monotonic cache protection: never overwrite a valid RobotFileParser with None.
            if should_cache and (existing is None or parser is not None):
                self._robots_cache[origin] = parser
            return self._robots_cache.get(origin, parser)

    def _store_robots_url_cache(
        self,
        url_key: tuple[str, str, int, str, str, str],
        parser: RobotFileParser | None,
        *,
        should_cache: bool,
    ) -> None:
        with self._robots_lock:
            existing = self._robots_url_cache.get(url_key)
            if should_cache and (existing is None or parser is not None):
                self._robots_url_cache[url_key] = parser

    def _check_robots(
        self,
        client: httpx.Client,
        url: str,
        deadline: float,
        *,
        require_public_host: bool = False,
        standard_ports_only: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> None:
        if not self.respect_robots:
            return
        self._check_cancelled(cancel_event, "robots.txt check")
        page_origin = self._origin_key(url)
        with self._robots_lock:
            has_cached = page_origin in self._robots_cache
            rp = self._robots_cache.get(page_origin)

        if not has_cached:
            current_robots_url = f"{page_origin}/robots.txt"
            parser: RobotFileParser | None = None
            should_cache = False

            for hop in range(MAX_REDIRECTS + 1):
                self._check_cancelled(cancel_event, "robots.txt redirect hop")
                pinned_peer: tuple[str, str, int] | None = None
                if require_public_host:
                    is_mock_hop = self._is_in_memory_mock_transport(
                        self._effective_transport_for_url(client, current_robots_url)
                    )
                    pinned_peer = self._resolve_public_ip(
                        current_robots_url,
                        deadline,
                        skip_os_dns_for_mock=is_mock_hop,
                        standard_ports_only=standard_ports_only,
                    )
                    if pinned_peer is None:
                        raise CandidateSkipError(
                            "ssrf_blocked",
                            f"Refusing non-public or unresolvable robots.txt target {current_robots_url}",
                        )
                hop_origin = self._origin_key(current_robots_url)
                hop_parsed = urlparse(current_robots_url)
                hop_path = hop_parsed.path or "/"
                is_canonical_robots = (
                    hop_path == "/robots.txt" and not hop_parsed.params and not hop_parsed.query
                )
                hop_scheme, hop_host, hop_port = self._normalize_origin(current_robots_url)
                hop_url_key = (
                    hop_scheme,
                    hop_host,
                    hop_port,
                    hop_path,
                    hop_parsed.params,
                    hop_parsed.query,
                )
                hop_lock = self._acquire_origin_lock(hop_origin, deadline)
                next_robots_url: str | None = None
                try:
                    # Re-check cache after acquiring this hop's origin lock.
                    with self._robots_lock:
                        if page_origin in self._robots_cache:
                            rp = self._robots_cache[page_origin]
                            should_cache = False
                            parser = rp
                            break
                        if is_canonical_robots and hop_origin in self._robots_cache:
                            parser = self._robots_cache[hop_origin]
                            should_cache = True
                            break
                        if not is_canonical_robots and hop_url_key in self._robots_url_cache:
                            parser = self._robots_url_cache[hop_url_key]
                            should_cache = True
                            break

                    rem = self._remaining_timeout(deadline, f"robots.txt fetch for {hop_origin}")
                    req_url = current_robots_url
                    extra_headers: dict[str, str] | None = None
                    extra_ext: dict[str, Any] | None = None
                    req_client, req_tr, is_ephemeral = _isolate_request_client(
                        client, current_robots_url, min(rem, 5.0), follow_redirects=False
                    )
                    if require_public_host and _is_proxy_transport(req_tr):
                        raise CandidateSkipError(
                            "ssrf_blocked",
                            f"Refusing unpinned proxy transport for {current_robots_url} under SSRF guard.",
                        )
                    if (
                        require_public_host
                        and pinned_peer is not None
                        and pinned_peer[0]
                        and self._should_pin_transport(req_tr)
                    ):
                        if req_client is None or not is_ephemeral:
                            # Fail closed if a non-MockTransport cannot be isolated onto a fresh pool.
                            raise CandidateSkipError(
                                "ssrf_blocked",
                                f"Cannot guarantee isolated pinned connection for {current_robots_url}.",
                            )
                        src_pool = getattr(req_tr, "_pool", None)
                        is_h2 = bool(getattr(src_pool, "_http2", False))
                        req_url, extra_headers, extra_ext = self._pin_url_to_ip(
                            current_robots_url, *pinned_peer, close_connection=not is_h2
                        )
                    elif req_client is None:
                        req_client = client

                    watchdog_aborted, stop_watchdog = (
                        _start_request_watchdog(
                            transport=req_tr,
                            deadline=deadline,
                            cancel_event=cancel_event,
                        )
                        if is_ephemeral
                        else (threading.Event(), lambda: None)
                    )
                    timed_out = False
                    try:
                        with req_client.stream(
                            "GET",
                            req_url,
                            headers=extra_headers,
                            extensions=extra_ext,
                            timeout=min(rem, 5.0),
                            follow_redirects=False,
                        ) as resp:
                            if watchdog_aborted.is_set():
                                timed_out = True
                                self._check_cancelled(cancel_event, "robots.txt headers")
                                raise CandidateSkipError(
                                    "http_timeout",
                                    f"Per-site deadline ({self.timeout_s}s) exceeded reading {current_robots_url}.",
                                )
                            self._remaining_timeout(deadline, f"robots.txt response for {hop_origin}")
                            if resp.status_code in {301, 302, 303, 307, 308}:
                                location = resp.headers.get("location")
                                if not location or hop >= MAX_REDIRECTS:
                                    break
                                next_robots_url = urljoin(current_robots_url, location.strip())
                            elif resp.status_code == 200:
                                raw_robots, body_timed_out, body_exceeded, body_err = (
                                    _read_stream_bytes_bounded(
                                        resp,
                                        deadline=deadline,
                                        max_bytes=512 * 1024,
                                        cancel_event=cancel_event,
                                    )
                                )
                                if body_timed_out or watchdog_aborted.is_set():
                                    timed_out = True
                                    self._check_cancelled(cancel_event, "robots.txt body read")
                                    raise CandidateSkipError(
                                        "http_timeout",
                                        f"Per-site deadline ({self.timeout_s}s) exceeded reading {current_robots_url}.",
                                    )
                                if body_exceeded:
                                    # Fail closed: never parse or cache a truncated robots.txt as permission.
                                    raise CandidateSkipError(
                                        "robots_truncated",
                                        f"robots.txt at {current_robots_url} exceeded 512 KiB size cap; failing closed.",
                                    )
                                if body_err is not None:
                                    raise body_err
                                robots_text = (raw_robots or b"").decode("utf-8", errors="replace")
                                if robots_text:
                                    rp_new = RobotFileParser()
                                    rp_new.set_url(current_robots_url)
                                    rp_new.parse(robots_text.splitlines())
                                    parser = rp_new
                                    should_cache = True
                                    if is_canonical_robots:
                                        self._store_robots_cache(hop_origin, parser, should_cache=True)
                                    else:
                                        self._store_robots_url_cache(hop_url_key, parser, should_cache=True)
                            elif 400 <= resp.status_code < 500:
                                # Explicit absence (e.g. 404/410) may be cached as None; 5xx must not.
                                parser = None
                                should_cache = True
                                if is_canonical_robots:
                                    self._store_robots_cache(hop_origin, None, should_cache=True)
                                else:
                                    self._store_robots_url_cache(hop_url_key, None, should_cache=True)
                            else:
                                parser = None
                                should_cache = False
                    except httpx.TimeoutException as exc:
                        raise CandidateSkipError(
                            "http_timeout",
                            f"Timed out fetching {current_robots_url} within {self.timeout_s}s budget: {exc}",
                        ) from exc
                    except httpx.HTTPError as exc:
                        if timed_out or watchdog_aborted.is_set() or time.monotonic() >= deadline:
                            self._check_cancelled(cancel_event, "robots.txt fetch")
                            raise CandidateSkipError(
                                "http_timeout",
                                f"Timed out reading {current_robots_url} within deadline: {exc}",
                            ) from exc
                        # Transient transport error: do NOT poison robots cache with None.
                        parser = None
                        should_cache = False
                        break
                    finally:
                        stop_watchdog()
                        if is_ephemeral and req_client is not None:
                            try:
                                req_client.close()
                            except Exception:  # noqa: BLE001
                                pass
                finally:
                    hop_lock.release()

                if next_robots_url is not None:
                    current_robots_url = next_robots_url
                    continue
                break

            rp = self._store_robots_cache(page_origin, parser, should_cache=should_cache)

        if rp is not None and not rp.can_fetch(USER_AGENT, url):
            raise CandidateSkipError(
                "robots_disallowed",
                f"robots.txt disallows fetching {url}",
            )

    def _get_following_robots(
        self,
        client: httpx.Client,
        url: str,
        deadline: float,
        *,
        label: str,
        cancel_event: threading.Event | None = None,
        session_cookies: httpx.Cookies | None = None,
    ) -> tuple[httpx.Response, str]:
        """Execute GET with manual redirect stepping, anti-SSRF per hop, per-origin serialization, robots.txt per hop, and scoped cookies."""
        current_url = url
        for hop in range(MAX_REDIRECTS + 1):
            self._check_cancelled(cancel_event, f"{label} hop {hop}")
            pinned_peer: tuple[str, str, int] | None = None
            if self.enforce_ssrf:
                is_mock_hop = self._is_in_memory_mock_transport(
                    self._effective_transport_for_url(client, current_url)
                )
                pinned_peer = self._resolve_public_ip(
                    current_url,
                    deadline,
                    skip_os_dns_for_mock=is_mock_hop,
                    standard_ports_only=True,
                )
                if pinned_peer is None:
                    raise CandidateSkipError(
                        "ssrf_blocked",
                        f"Blocked non-public, non-standard-port, or unresolvable target URL ({current_url}).",
                    )
            # Enforce robots.txt first (acquires/releases one origin lock per robots hop, never nested).
            self._check_robots(
                client,
                current_url,
                deadline,
                require_public_host=self.enforce_ssrf,
                cancel_event=cancel_event,
            )
            origin = self._origin_key(current_url)
            origin_lock = self._acquire_origin_lock(origin, deadline)
            try:
                self._check_cancelled(cancel_event, f"{label} GET")
                rem = self._remaining_timeout(deadline, f"{label} GET {current_url}")
                hop_cookies = _filter_cookies_for_url(session_cookies, current_url)
                req_client, req_tr, is_ephemeral = _isolate_request_client(
                    client,
                    current_url,
                    rem,
                    follow_redirects=False,
                    cookies=hop_cookies,
                )
                if self.enforce_ssrf and _is_proxy_transport(req_tr):
                    if is_ephemeral and req_client is not None:
                        try:
                            req_client.close()
                        except Exception:  # noqa: BLE001
                            pass
                    raise CandidateSkipError(
                        "ssrf_blocked",
                        f"Refusing unpinned proxy transport for {current_url} under SSRF guard.",
                    )
                req_url = current_url
                extra_headers: dict[str, str] | None = None
                extra_ext: dict[str, Any] | None = None
                if (
                    self.enforce_ssrf
                    and pinned_peer is not None
                    and pinned_peer[0]
                    and self._should_pin_transport(req_tr)
                ):
                    if req_client is None or not is_ephemeral:
                        raise CandidateSkipError(
                            "ssrf_blocked",
                            f"Cannot guarantee isolated pinned connection for {current_url}.",
                        )
                    src_pool = getattr(req_tr, "_pool", None)
                    is_h2 = bool(getattr(src_pool, "_http2", False))
                    req_url, extra_headers, extra_ext = self._pin_url_to_ip(
                        current_url, *pinned_peer, close_connection=not is_h2
                    )
                    # Compute RFC 6265 cookies against canonical hostname URL before IP-pinned send
                    # (httpx would fail to match domain cookies against the literal IP URL).
                    req_client.cookies.clear()
                    cookie_hdr = _build_cookie_header_for_url(session_cookies, current_url)
                    if cookie_hdr:
                        extra_headers["Cookie"] = cookie_hdr
                elif req_client is None:
                    req_client = client
                watchdog_aborted, stop_watchdog = (
                    _start_request_watchdog(
                        transport=req_tr,
                        deadline=deadline,
                        cancel_event=cancel_event,
                    )
                    if is_ephemeral
                    else (threading.Event(), lambda: None)
                )
                try:
                    resp = req_client.get(
                        req_url,
                        headers=extra_headers,
                        extensions=extra_ext,
                        timeout=rem,
                        follow_redirects=False,
                    )
                    if session_cookies is not None:
                        if req_url != current_url:
                            # Bind Set-Cookie attributes to the canonical hostname, not the pinned IP.
                            orig_req = resp._request
                            try:
                                resp._request = httpx.Request("GET", current_url)
                                session_cookies.extract_cookies(resp)
                            finally:
                                resp._request = orig_req
                        else:
                            session_cookies.extract_cookies(resp)
                except httpx.TimeoutException as exc:
                    self._check_cancelled(cancel_event, f"{label} GET")
                    raise CandidateSkipError(
                        "http_timeout",
                        f"Request timed out during {label} ({current_url}): {exc}",
                    ) from exc
                except httpx.HTTPError as exc:
                    self._check_cancelled(cancel_event, f"{label} GET")
                    if watchdog_aborted.is_set() or time.monotonic() >= deadline:
                        raise CandidateSkipError(
                            "http_timeout",
                            f"Request timed out during {label} ({current_url}): {exc}",
                        ) from exc
                    raise CandidateSkipError(
                        "http_fetch_error",
                        f"HTTP error during {label} ({current_url}): {exc}",
                    ) from exc
                finally:
                    stop_watchdog()
                    if is_ephemeral and req_client is not None:
                        try:
                            req_client.close()
                        except Exception:  # noqa: BLE001
                            pass
            finally:
                origin_lock.release()

            self._remaining_timeout(deadline, f"{label} response from {current_url}")

            if resp.status_code in {301, 302, 303, 307, 308}:
                location = resp.headers.get("location")
                if not location:
                    return resp, current_url
                if hop >= MAX_REDIRECTS:
                    raise CandidateSkipError(
                        "http_too_many_redirects",
                        f"Exceeded {MAX_REDIRECTS} redirects starting from {url}.",
                        http_status=resp.status_code,
                    )
                current_url = urljoin(current_url, location.strip())
                continue
            return resp, current_url

        raise CandidateSkipError(
            "http_too_many_redirects",
            f"Exceeded {MAX_REDIRECTS} redirects starting from {url}.",
        )

    def _resolve_host_ips(self, hostname: str, port: int) -> list[str]:
        """Resolve host IPs for SSRF verification (overridable in offline tests)."""
        if self._ip_resolver is not None:
            return list(self._ip_resolver(hostname, port))
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        return [str(info[4][0]) for info in infos if info and info[4]]

    @staticmethod
    def is_public_ip(ip_str: str) -> bool:
        """Return True iff `ip_str` (and any embedded IPv4-mapped/6to4/Teredo address) is globally routable."""
        try:
            ip_obj = ipaddress.ip_address(ip_str.split("%", 1)[0])
        except ValueError:
            return False
        addrs: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip_obj]
        if isinstance(ip_obj, ipaddress.IPv6Address):
            if ip_obj.ipv4_mapped is not None:
                addrs.append(ip_obj.ipv4_mapped)
            if ip_obj.sixtofour is not None:
                addrs.append(ip_obj.sixtofour)
            if ip_obj.teredo is not None:
                addrs.extend(ip_obj.teredo)
        for addr in addrs:
            if not bool(addr.is_global) or (
                addr.is_private
                or addr.is_loopback
                or addr.is_link_local
                or addr.is_multicast
                or addr.is_reserved
                or addr.is_unspecified
            ):
                return False
        return True

    def _resolve_public_ip(
        self,
        url: str,
        deadline: float,
        *,
        skip_os_dns_for_mock: bool = False,
        standard_ports_only: bool = True,
    ) -> tuple[str, str, int] | None:
        """Validate URL and resolve a verified public IP within the absolute monotonic deadline.

        Enforces http/https scheme, standard public ports (80/443 when `standard_ports_only=True`),
        non-local hostnames, and global public IPv4/IPv6 addresses (rejecting private, loopback,
        link-local, multicast, reserved, unspecified, and IPv4-mapped IPv6 addresses).
        """
        rem = deadline - time.monotonic()
        if rem <= 0.01:
            return None
        try:
            parsed = urlparse(url)
            scheme = (parsed.scheme or "").lower()
            hostname = (parsed.hostname or "").lower().strip("[]")
            port = (443 if scheme == "https" else 80) if parsed.port is None else parsed.port
        except ValueError:
            return None

        if scheme not in {"http", "https"} or not hostname or port <= 0:
            return None
        if standard_ports_only and port not in {80, 443}:
            return None
        if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(
            (".local", ".internal")
        ):
            return None

        # Literal IP check (fast path, no DNS required).
        try:
            ip_norm = hostname.split("%", 1)[0]
            ipaddress.ip_address(ip_norm)
            return (ip_norm, hostname, port) if self.is_public_ip(ip_norm) else None
        except ValueError:
            pass

        # Validate IDNA syntax locally before resolution so malformed labels never escape.
        try:
            hostname.encode("idna")
        except UnicodeError:
            return None

        # On pure offline MockTransport with no injected/overridden resolver, skip real OS DNS
        # after passing all scheme, port, hostname, literal-IP, and IDNA checks above.
        if (
            skip_os_dns_for_mock
            and self._ip_resolver is None
            and type(self)._resolve_host_ips is LiveHttpFetcher._resolve_host_ips
            and socket.getaddrinfo is _ORIG_GETADDRINFO
        ):
            return ("", hostname, port)

        # Bound DNS resolution strictly against the remaining absolute deadline.
        done = threading.Event()
        box: dict[str, Any] = {"ips": None}

        def _do_resolve() -> None:
            try:
                box["ips"] = self._resolve_host_ips(hostname, port)
            except Exception:  # noqa: BLE001 - treat any resolver/IDNA/OS error as blocked
                box["ips"] = None
            finally:
                done.set()

        th = threading.Thread(target=_do_resolve, daemon=True)
        th.start()
        wait_s = max(0.005, deadline - time.monotonic())
        if not done.wait(timeout=wait_s):
            return None
        if time.monotonic() >= deadline:
            return None

        ips = box["ips"]
        if not isinstance(ips, list) or not ips:
            return None
        if not all(isinstance(ip, str) and self.is_public_ip(ip) for ip in ips):
            return None
        return (ips[0].split("%", 1)[0], hostname, port)

    def fetch_image_bytes(
        self,
        url: str,
        *,
        max_bytes: int = MAX_RERANK_IMAGE_BYTES,
        timeout_s: float = 1.5,
    ) -> tuple[bytes, str] | None:
        """Politely fetch a public merchant hero image for visual reranking.

        Enforces:
        - Single absolute monotonic deadline across DNS, robots.txt, redirects, and body reads;
        - Anti-SSRF public IP check + peer pinning on EVERY robots.txt hop and EVERY image hop;
        - Normalized per-origin lock + monotonic robots.txt & query-isolated redirect cache;
        - Hard size cap (default 1.5 MB) checked on Content-Length and during streaming;
        - Allowed MIME types (image/jpeg, image/png, image/webp) verified by real magic bytes.
        Fails soft (returns None) on any violation, invalid URL/IDNA, timeout, or transport error.
        """
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        owned = self._external_client is None
        client = self._get_client()
        current_url = url
        try:
            img_std_ports = not self._allow_nonstandard_ports
            for hop in range(MAX_REDIRECTS + 1):
                if time.monotonic() >= deadline:
                    return None
                pinned = self._resolve_public_ip(
                    current_url, deadline, standard_ports_only=img_std_ports
                )
                if pinned is None:
                    return None
                try:
                    self._check_robots(
                        client,
                        current_url,
                        deadline,
                        require_public_host=True,
                        standard_ports_only=img_std_ports,
                    )
                except (CandidateSkipError, ValueError, UnicodeError):
                    return None

                try:
                    origin = self._origin_key(current_url)
                    origin_lock = self._acquire_origin_lock(origin, deadline)
                except (CandidateSkipError, ValueError):
                    return None

                next_url: str | None = None
                try:
                    rem = deadline - time.monotonic()
                    if rem <= 0.02:
                        return None
                    req_url = current_url
                    extra_headers: dict[str, str] | None = None
                    extra_ext: dict[str, Any] | None = None
                    req_client, req_tr, is_ephemeral = _isolate_request_client(
                        client, current_url, rem, follow_redirects=False
                    )
                    if _is_proxy_transport(req_tr):
                        if is_ephemeral and req_client is not None:
                            try:
                                req_client.close()
                            except Exception:  # noqa: BLE001
                                pass
                        return None
                    if self._should_pin_transport(req_tr):
                        if req_client is None or not is_ephemeral:
                            return None
                        src_pool = getattr(req_tr, "_pool", None)
                        is_h2 = bool(getattr(src_pool, "_http2", False))
                        req_url, extra_headers, extra_ext = self._pin_url_to_ip(
                            current_url, *pinned, close_connection=not is_h2
                        )
                    elif req_client is None:
                        return None

                    watchdog_aborted, stop_watchdog = (
                        _start_request_watchdog(
                            transport=req_tr,
                            deadline=deadline,
                        )
                        if is_ephemeral
                        else (threading.Event(), lambda: None)
                    )
                    try:
                        with req_client.stream(
                            "GET",
                            req_url,
                            headers=extra_headers,
                            extensions=extra_ext,
                            timeout=rem,
                            follow_redirects=False,
                        ) as resp:
                            if watchdog_aborted.is_set() or time.monotonic() >= deadline:
                                return None
                            if resp.status_code in {301, 302, 303, 307, 308}:
                                location = resp.headers.get("location")
                                if not location or hop >= MAX_REDIRECTS:
                                    return None
                                next_url = urljoin(current_url, location.strip())
                            else:
                                if resp.status_code != 200:
                                    return None
                                ctype = (
                                    (resp.headers.get("content-type") or "")
                                    .split(";", 1)[0]
                                    .strip()
                                    .lower()
                                )
                                if ctype not in ALLOWED_IMAGE_MIME_TYPES:
                                    return None
                                clen_raw = resp.headers.get("content-length")
                                if clen_raw:
                                    try:
                                        if int(clen_raw) > max_bytes:
                                            return None
                                    except ValueError:
                                        pass
                                raw_bytes, body_timed_out, body_exceeded, body_err = (
                                    _read_stream_bytes_bounded(
                                        resp,
                                        deadline=deadline,
                                        max_bytes=max_bytes,
                                    )
                                )
                                if (
                                    body_timed_out
                                    or body_exceeded
                                    or body_err is not None
                                    or raw_bytes is None
                                    or watchdog_aborted.is_set()
                                ):
                                    return None
                                real_mime = detect_image_mime(raw_bytes)
                                if real_mime not in ALLOWED_IMAGE_MIME_TYPES:
                                    return None
                                return raw_bytes, real_mime
                    finally:
                        stop_watchdog()
                        if is_ephemeral and req_client is not None:
                            try:
                                req_client.close()
                            except Exception:  # noqa: BLE001
                                pass
                except (httpx.HTTPError, CandidateSkipError, ValueError, UnicodeError):
                    return None
                finally:
                    origin_lock.release()

                if next_url is not None:
                    current_url = next_url
                    continue
                return None
            return None
        except Exception:  # noqa: BLE001 - thumbnail failure must never abort reranking
            return None
        finally:
            if owned:
                client.close()

    def fetch_snapshot(
        self,
        url: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> SnapshotBundle:
        """Fetch a live merchant product page (plus Shopify public endpoints) under one deadline."""
        deadline = time.monotonic() + self.timeout_s
        owned = self._external_client is None
        client = self._get_client()
        # Snapshot-scoped RFC 6265 cookie jar (domain/path/Secure enforced by http.cookiejar)
        # preserves same-merchant storefront session cookies across HTML -> .js -> .json while
        # keeping per-request connection pools strictly isolated.
        session_cookies = httpx.Cookies()
        if self._external_client is not None:
            for ck in self._external_client.cookies.jar:
                session_cookies.jar.set_cookie(copy.copy(ck))
        try:
            self._check_cancelled(cancel_event, "snapshot start")
            resp, final_url = self._get_following_robots(
                client,
                url,
                deadline,
                label="html",
                cancel_event=cancel_event,
                session_cookies=session_cookies,
            )
            status = resp.status_code
            if status == 403:
                raise CandidateSkipError(
                    "http_403_blocked",
                    f"HTTP 403 Forbidden from {final_url}; refusing anti-bot bypass.",
                    http_status=403,
                )
            if status == 429:
                raise CandidateSkipError(
                    "http_429_rate_limited",
                    f"HTTP 429 Too Many Requests from {final_url}; skipping without bypass.",
                    http_status=429,
                )
            if status != 200:
                raise CandidateSkipError(
                    f"http_status_{status}",
                    f"Non-200 HTTP status {status} from {final_url}.",
                    http_status=status,
                )

            html_bytes = resp.content
            html_text = resp.text
            if _looks_like_bot_challenge(html_text):
                raise CandidateSkipError(
                    "bot_challenge_detected",
                    f"Bot/CAPTCHA challenge detected at {final_url}; zero bypass attempted.",
                    http_status=status,
                )

            shopify_js: dict[str, Any] | None = None
            shopify_js_bytes: bytes | None = None
            shopify_js_url: str | None = None
            shopify_json: dict[str, Any] | None = None
            shopify_json_bytes: bytes | None = None
            shopify_json_url: str | None = None

            handle_info = _detect_shopify_endpoints(final_url, html_text)
            if handle_info is not None:
                js_url, json_url = handle_info
                # Fetch /products/<handle>.js under the SAME monotonic deadline, robots & scoped cookies
                js_resp, js_final_url = self._get_following_robots(
                    client,
                    js_url,
                    deadline,
                    label="shopify_js",
                    cancel_event=cancel_event,
                    session_cookies=session_cookies,
                )
                if js_resp.status_code == 429:
                    raise CandidateSkipError(
                        "http_429_rate_limited",
                        f"HTTP 429 Too Many Requests on auxiliary Shopify .js ({js_final_url}).",
                        http_status=429,
                    )
                if js_resp.status_code == 403:
                    raise CandidateSkipError(
                        "http_403_blocked",
                        f"HTTP 403 Forbidden on auxiliary Shopify .js ({js_final_url}).",
                        http_status=403,
                    )
                if js_resp.status_code == 200:
                    try:
                        parsed_js = js_resp.json()
                    except ValueError:
                        parsed_js = None
                    if isinstance(parsed_js, dict) and isinstance(parsed_js.get("variants"), list):
                        shopify_js = parsed_js
                        shopify_js_bytes = js_resp.content
                        shopify_js_url = js_final_url

                # Fetch /products/<handle>.json as independent secondary check when .js succeeded
                if shopify_js is not None:
                    json_resp, json_final_url = self._get_following_robots(
                        client,
                        json_url,
                        deadline,
                        label="shopify_json",
                        cancel_event=cancel_event,
                        session_cookies=session_cookies,
                    )
                    if json_resp.status_code == 429:
                        raise CandidateSkipError(
                            "http_429_rate_limited",
                            f"HTTP 429 Too Many Requests on auxiliary Shopify .json ({json_final_url}).",
                            http_status=429,
                        )
                    if json_resp.status_code == 403:
                        raise CandidateSkipError(
                            "http_403_blocked",
                            f"HTTP 403 Forbidden on auxiliary Shopify .json ({json_final_url}).",
                            http_status=403,
                        )
                    if json_resp.status_code == 200:
                        try:
                            parsed_json = json_resp.json()
                        except ValueError:
                            parsed_json = None
                        if isinstance(parsed_json, dict) and isinstance(
                            parsed_json.get("product"), dict
                        ):
                            shopify_json = parsed_json
                            shopify_json_bytes = json_resp.content
                            shopify_json_url = json_final_url
                    elif json_resp.status_code not in {404, 410}:
                        raise CandidateSkipError(
                            f"http_status_{json_resp.status_code}",
                            f"Unexpected HTTP {json_resp.status_code} on auxiliary Shopify .json "
                            f"({json_final_url}).",
                            http_status=json_resp.status_code,
                        )

            observed_at = utc_now_iso()
            digest = compute_snapshot_sha256(html_bytes, shopify_js_bytes, shopify_json_bytes)
            return SnapshotBundle(
                requested_url=url,
                final_url=final_url,
                http_status=status,
                observed_at=observed_at,
                snapshot_sha256=digest,
                html_text=html_text,
                shopify_js=shopify_js,
                shopify_js_url=shopify_js_url,
                shopify_json=shopify_json,
                shopify_json_url=shopify_json_url,
            )
        finally:
            if owned:
                client.close()


def _looks_like_bot_challenge(html_text: str) -> bool:
    if len(html_text) > 80_000:
        return False
    lower = html_text.lower()
    if '<script type="application/ld+json"' in lower or "shopify.shop" in lower:
        return False
    return any(pat.search(html_text) for pat in _BOT_CHALLENGE_PATTERNS)


def _detect_shopify_endpoints(final_url: str, html_text: str) -> tuple[str, str] | None:
    parsed = urlparse(final_url)
    match = _SHOPIFY_HANDLE_RE.search(parsed.path or "")
    if not match:
        return None
    handle = match.group(1)
    lower = html_text.lower()
    if not any(
        marker in lower
        for marker in ("cdn.shopify.com", "shopify.shop", "shopify-section", "shopifyanalytics")
    ):
        return None
    base = f"{parsed.scheme}://{parsed.netloc}/products/{handle}"
    return f"{base}.js", f"{base}.json"
