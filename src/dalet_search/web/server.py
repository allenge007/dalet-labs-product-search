"""Stdlib HTTP server & security handler for local demo and --public-byok API mode.

Serves the single canonical frontend (`docs/index.html`) without duplicating HTML in Python.
"""

from __future__ import annotations

from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
from pathlib import Path
import secrets
from typing import Any
from urllib.parse import parse_qs, urlparse

from dalet_search.models import (
    ProviderNotConfiguredError,
    ReferenceImage,
    decode_reference_image_base64,
    sanitize_error_detail,
)
from dalet_search.web.jobs import (
    ALLOWED_LOOPBACK_HOSTS,
    DEFAULT_DEMO_MODEL,
    DEFAULT_FIXTURES_DIR,
    PUBLIC_BYOK_MAX_BODY_BYTES,
    PUBLIC_BYOK_MAX_QUERY_CHARS,
    DemoState,
    RateLimitError,
    SearchBusyError,
    _FORBIDDEN_QUERY_KEY_PARAMS,
    _collect_known_secrets,
    _normalize_cors_origin,
    _sanitize_error_text,
    read_packaged_doc_text,
    resolve_verified_repo_docs_dir,
)

DEFAULT_PUBLIC_HTML_PATH = Path(__file__).resolve().parents[3] / "docs" / "index.html"
_LOCAL_CSRF_PLACEHOLDER = "<!-- __LOCAL_CSRF_SCRIPT__ -->"


def load_frontend_html(
    *,
    csrf_token: str | None = None,
    html_path: Path | None = None,
) -> str:
    """Load the single canonical `docs/index.html`, preferring packaged wheel assets over repo fallback."""
    raw: str | None = None
    if html_path is not None and html_path.is_file():
        try:
            raw = html_path.read_text(encoding="utf-8")
        except OSError:
            raw = None
    if raw is None:
        raw = read_packaged_doc_text("index.html")
    if raw is None and html_path is None:
        repo_docs = resolve_verified_repo_docs_dir(__file__)
        if repo_docs is not None:
            candidate = repo_docs / "index.html"
            if candidate.is_file():
                try:
                    raw = candidate.read_text(encoding="utf-8")
                except OSError:
                    raw = None
    if raw is None:
        return (
            "<!doctype html><html lang='en'><body><h1>Dalet Product Search API</h1>"
            "<p>Use <code>GET /api/health</code> and <code>POST /api/search-jobs</code>.</p></body></html>"
        )
    if csrf_token:
        safe_token = json.dumps(csrf_token)
        injected = (
            f"<script>const DEMO_CSRF_TOKEN = {safe_token}; "
            f"window.__DALET_LOCAL_TOKEN__ = DEMO_CSRF_TOKEN;</script>"
        )
        return raw.replace(_LOCAL_CSRF_PLACEHOLDER, injected, 1)
    return raw.replace(_LOCAL_CSRF_PLACEHOLDER, "", 1)


class _DemoHandler(BaseHTTPRequestHandler):
    def __init__(self, *args: Any, state: DemoState, **kwargs: Any) -> None:
        self.state = state
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _matching_cors_origin(self) -> str | None:
        state = getattr(self, "state", None)
        headers = getattr(self, "headers", None)
        if state is None or headers is None or not getattr(state, "cors_origins", None):
            return None
        raw_origin = (headers.get("Origin") or "").strip()
        if not raw_origin:
            return None
        norm = _normalize_cors_origin(raw_origin)
        if norm and norm in state.cors_origins:
            return norm
        return None

    def _write_cors_headers(self) -> None:
        matched = self._matching_cors_origin()
        if matched:
            self.send_header("Access-Control-Allow-Origin", matched)
            self.send_header("Vary", "Origin")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Content-Type, X-Provider-Api-Key, X-Demo-Token",
            )
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Max-Age", "600")

    def _send_json(
        self,
        payload: Any,
        status: int = HTTPStatus.OK,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8", errors="replace")
        self.send_response(status)
        self._write_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html: str, status: int = HTTPStatus.OK) -> None:
        raw = html.encode("utf-8")
        self.send_response(status)
        self._write_cors_headers()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _is_loopback_host(self, host: str) -> bool:
        cleaned = host.strip().lower().strip("[]")
        return cleaned in ALLOWED_LOOPBACK_HOSTS

    def _bound_port(self) -> int | None:
        srv = getattr(self, "server", None)
        addr = getattr(srv, "server_address", None)
        if isinstance(addr, tuple) and len(addr) >= 2 and isinstance(addr[1], int):
            return addr[1]
        return None

    def _extract_client_ip(self) -> str:
        addr = getattr(self, "client_address", None)
        peer_ip = str(addr[0]) if isinstance(addr, tuple) and addr else "127.0.0.1"
        if not getattr(self.state, "trust_proxy", False):
            return peer_ip
        xff = (self.headers.get("X-Forwarded-For") or "").strip()
        if not xff:
            return peer_ip
        for part in reversed([p.strip() for p in xff.split(",") if p.strip()]):
            try:
                return str(ipaddress.ip_address(part))
            except ValueError:
                continue
        return peer_ip

    def _is_same_host_origin(self, origin: str) -> bool:
        host_hdr = (self.headers.get("Host") or "").strip()
        if not host_hdr:
            return False
        p_host = urlparse(f"http://{host_hdr}")
        p_orig = urlparse(origin)
        try:
            o_port = p_orig.port
            h_port = p_host.port
        except ValueError:
            return False
        o_scheme = (p_orig.scheme or "").lower()
        if o_scheme not in {"http", "https"} or not p_orig.hostname or not p_host.hostname:
            return False
        eff_o_port = o_port if o_port is not None else (443 if o_scheme == "https" else 80)
        eff_h_port = h_port if h_port is not None else (443 if o_scheme == "https" else 80)
        return (p_orig.hostname.lower(), eff_o_port) == (p_host.hostname.lower(), eff_h_port)

    def _has_query_api_key(self) -> bool:
        qs = parse_qs(urlparse(self.path).query, keep_blank_values=True)
        return any(k.lower() in _FORBIDDEN_QUERY_KEY_PARAMS for k in qs)

    def _verify_public_byok_security(
        self, *, require_json_content_type: bool
    ) -> tuple[bool, int, str]:
        if self._has_query_api_key():
            return (
                False,
                HTTPStatus.BAD_REQUEST,
                "API key must be passed in the X-Provider-Api-Key header, never in the URL query string.",
            )
        raw_origin = (self.headers.get("Origin") or "").strip()
        if raw_origin:
            norm_origin = _normalize_cors_origin(raw_origin)
            allowed_by_cors = bool(norm_origin and norm_origin in self.state.cors_origins)
            if not allowed_by_cors and not self._is_same_host_origin(raw_origin):
                return False, HTTPStatus.FORBIDDEN, "Origin not allowed by CORS policy."
        if require_json_content_type:
            content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if content_type != "application/json":
                return False, HTTPStatus.FORBIDDEN, "Content-Type must be application/json."
        return True, HTTPStatus.OK, ""

    def _verify_request_security(
        self, *, require_json_content_type: bool
    ) -> tuple[bool, int, str]:
        """Enforce loopback Host, exact same-origin Origin/Referer, per-server CSRF token, and optional JSON Content-Type."""
        if getattr(self.state, "public_byok", False):
            return self._verify_public_byok_security(
                require_json_content_type=require_json_content_type
            )
        bound_port = self._bound_port()

        host_hdr = (self.headers.get("Host") or "").strip()
        if not host_hdr:
            return False, HTTPStatus.FORBIDDEN, "Missing Host header."
        parsed_host = urlparse(f"http://{host_hdr}")
        try:
            host_port = parsed_host.port
        except ValueError:
            return False, HTTPStatus.FORBIDDEN, "Invalid Host header port."
        req_host = (parsed_host.hostname or "").lower()
        if not req_host or not self._is_loopback_host(req_host):
            return False, HTTPStatus.FORBIDDEN, "Non-loopback Host header rejected."
        if bound_port is not None and host_port is not None and host_port != bound_port:
            return False, HTTPStatus.FORBIDDEN, "Host port mismatch."
        req_port = (
            host_port if host_port is not None else (bound_port if bound_port is not None else 80)
        )

        if require_json_content_type:
            content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if content_type != "application/json":
                return False, HTTPStatus.FORBIDDEN, "Content-Type must be application/json."

        for hdr_name in ("Origin", "Referer"):
            raw_val = (self.headers.get(hdr_name) or "").strip()
            if not raw_val:
                continue
            p = urlparse(raw_val)
            try:
                p_port = p.port
            except ValueError:
                return False, HTTPStatus.FORBIDDEN, f"Invalid {hdr_name} port."
            hdr_host = (p.hostname or "").lower()
            hdr_port = p_port if p_port is not None else (443 if p.scheme.lower() == "https" else 80)
            if p.scheme.lower() != "http" or not hdr_host or not self._is_loopback_host(hdr_host):
                return False, HTTPStatus.FORBIDDEN, f"Untrusted {hdr_name} header rejected."
            if (hdr_host, hdr_port) != (req_host, req_port):
                return False, HTTPStatus.FORBIDDEN, f"{hdr_name} does not match request Host origin."

        expected_token = getattr(self.state, "csrf_token", None)
        if not isinstance(expected_token, str) or not expected_token:
            return False, HTTPStatus.FORBIDDEN, "Missing server CSRF token."
        provided_token = (self.headers.get("X-Demo-Token") or "").strip()
        if not provided_token or not secrets.compare_digest(provided_token, expected_token):
            return False, HTTPStatus.FORBIDDEN, "Missing or invalid X-Demo-Token."

        return True, HTTPStatus.OK, ""

    def _verify_post_security(self) -> tuple[bool, int, str]:
        return self._verify_request_security(require_json_content_type=True)

    def do_OPTIONS(self) -> None:  # noqa: N802
        raw_origin = (self.headers.get("Origin") or "").strip()
        if raw_origin:
            norm = _normalize_cors_origin(raw_origin)
            if not (norm and norm in self.state.cors_origins) and not self._is_same_host_origin(
                raw_origin
            ):
                self._send_json(
                    {"error": "Origin not allowed by CORS policy."}, status=HTTPStatus.FORBIDDEN
                )
                return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._write_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/health":
            self._send_json(self.state.get_health())
            return
        if path == "/" or path == "/index.html":
            is_public = bool(getattr(self.state, "public_byok", False))
            rendered = load_frontend_html(
                csrf_token=None if is_public else self.state.csrf_token,
            )
            self._send_html(rendered)
            return
        if path == "/recorded-runs.json":
            self._send_json(self.state.get_recorded_runs())
            return
        if path == "/api/status":
            self._send_json(self.state.get_status())
            return
        if path == "/api/recorded-runs":
            self._send_json(self.state.get_recorded_runs())
            return
        if path == "/api/latest-live":
            latest = self.state.get_latest_live()
            self._send_json({"available": latest is not None, "data": latest})
            return
        if path == "/api/fixtures":
            self._send_json(self.state.get_fixtures())
            return
        if path.startswith("/api/search-jobs/"):
            is_public = bool(getattr(self.state, "public_byok", False))
            allowed, err_status, err_msg = self._verify_request_security(
                require_json_content_type=not is_public
            )
            if not allowed:
                self._send_json({"error": err_msg}, status=err_status)
                return
            job_id = path.removeprefix("/api/search-jobs/").strip("/")
            req_key = (self.headers.get("X-Provider-Api-Key") or "").strip() if is_public else None
            if is_public and not req_key:
                self._send_json(
                    {"error": "Missing X-Provider-Api-Key header."}, status=HTTPStatus.FORBIDDEN
                )
                return
            job = self.state.get_job(job_id, api_key=req_key) if job_id else None
            if job is None:
                self._send_json({"error": "Job not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(job)
            return
        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def _parse_search_post_body(
        self,
    ) -> tuple[dict[str, Any] | None, ReferenceImage | None, int, str]:
        is_public = bool(getattr(self.state, "public_byok", False))
        te_vals = (
            self.headers.get_all("Transfer-Encoding")
            if hasattr(self.headers, "get_all")
            else (
                [self.headers.get("Transfer-Encoding")]
                if self.headers.get("Transfer-Encoding")
                else []
            )
        )
        if te_vals:
            return (
                None,
                None,
                HTTPStatus.BAD_REQUEST,
                "Transfer-Encoding is not supported; send a fixed Content-Length JSON body.",
            )
        cl_vals = (
            self.headers.get_all("Content-Length")
            if hasattr(self.headers, "get_all")
            else (
                [self.headers.get("Content-Length")]
                if self.headers.get("Content-Length") is not None
                else []
            )
        )
        if not cl_vals:
            return (
                None,
                None,
                HTTPStatus.LENGTH_REQUIRED if is_public else HTTPStatus.BAD_REQUEST,
                "Content-Length header is required.",
            )
        if len(cl_vals) > 1 or any("," in str(v) for v in cl_vals):
            return None, None, HTTPStatus.BAD_REQUEST, "Duplicate or conflicting Content-Length headers."
        try:
            length = int(str(cl_vals[0]).strip())
        except ValueError:
            return None, None, HTTPStatus.BAD_REQUEST, "Invalid Content-Length header."
        max_len = PUBLIC_BYOK_MAX_BODY_BYTES if is_public else 6_200_000
        if length <= 0:
            return None, None, HTTPStatus.BAD_REQUEST, "Invalid JSON body size."
        if length > max_len:
            status = HTTPStatus.REQUEST_ENTITY_TOO_LARGE if is_public else HTTPStatus.BAD_REQUEST
            return None, None, status, f"Request body exceeds {max_len} byte limit."
        raw_bytes = self.rfile.read(length)
        if len(raw_bytes) != length:
            return None, None, HTTPStatus.BAD_REQUEST, "Truncated request body."
        try:
            body = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return None, None, HTTPStatus.BAD_REQUEST, "Malformed JSON request."
        if not isinstance(body, dict):
            return None, None, HTTPStatus.BAD_REQUEST, "Request body must be a JSON object."

        query = str(body.get("query") or "").strip()
        if is_public and len(query) > PUBLIC_BYOK_MAX_QUERY_CHARS:
            return (
                None,
                None,
                HTTPStatus.BAD_REQUEST,
                f"Query exceeds {PUBLIC_BYOK_MAX_QUERY_CHARS} character limit.",
            )
        ref_image: ReferenceImage | None = None
        raw_image = body.get("image_base64")
        if raw_image is not None and str(raw_image).strip():
            if is_public:
                return (
                    None,
                    None,
                    HTTPStatus.BAD_REQUEST,
                    "Reference image upload is disabled in public BYOK mode.",
                )
            try:
                ref_image = decode_reference_image_base64(str(raw_image))
            except ValueError as exc:
                return None, None, HTTPStatus.BAD_REQUEST, str(exc)

        if not query and ref_image is None:
            return None, None, HTTPStatus.BAD_REQUEST, "Query or reference photo must be provided."
        return body, ref_image, HTTPStatus.OK, ""

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path not in {"/api/search", "/api/search-jobs"}:
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return
        allowed, err_status, err_msg = self._verify_post_security()
        if not allowed:
            self._send_json({"error": err_msg}, status=err_status)
            return

        is_public = bool(getattr(self.state, "public_byok", False))
        req_api_key = (self.headers.get("X-Provider-Api-Key") or "").strip()
        if is_public and not req_api_key:
            self._send_json(
                {
                    "error": "Missing X-Provider-Api-Key header. Public BYOK mode requires your own provider API key per request."
                },
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        body, ref_image, parse_status, parse_err = self._parse_search_post_body()
        if body is None:
            self._send_json({"error": parse_err}, status=parse_status)
            return

        query = str(body.get("query") or "").strip()
        raw_limit = body.get("limit") if "limit" in body else body.get("max_results", 5)
        try:
            max_results = int(raw_limit)
            max_candidates = int(body.get("max_candidates", 30))
            max_rounds = int(body.get("max_rounds", 3))
            timeout_s = float(body.get("timeout_s", 9.0))
            enable_vision = bool(body.get("enable_vision_rerank", True))
        except (TypeError, ValueError):
            self._send_json({"error": "Invalid numeric parameter."}, status=HTTPStatus.BAD_REQUEST)
            return

        provider_arg = str(body.get("provider") or "openai").strip().lower()
        model_arg = body.get("model")
        model_str = (
            str(model_arg).strip() if model_arg is not None and str(model_arg).strip() else None
        )
        client_ip = self._extract_client_ip() if is_public else None
        secrets_bag = (
            (req_api_key,)
            if is_public
            else (
                *_collect_known_secrets(
                    use_magpie_oai=bool(getattr(self.state, "_use_magpie_oai", False))
                ),
                *([req_api_key] if req_api_key else []),
            )
        )

        if path == "/api/search-jobs":
            try:
                job_kwargs: dict[str, Any] = {
                    "query": query,
                    "max_results": max_results,
                    "max_candidates": max_candidates,
                    "max_rounds": max_rounds,
                    "timeout_s": timeout_s,
                    "reference_image": ref_image,
                    "enable_vision_rerank": enable_vision,
                }
                if is_public or provider_arg != "openai" or model_str is not None or req_api_key:
                    job_kwargs["provider"] = provider_arg
                    job_kwargs["model"] = model_str
                    job_kwargs["api_key"] = req_api_key or None
                if client_ip is not None:
                    job_kwargs["client_ip"] = client_ip
                job = self.state.start_live_job(**job_kwargs)
            except RateLimitError as exc:
                self._send_json(
                    {"error": str(exc)},
                    status=HTTPStatus.TOO_MANY_REQUESTS,
                    extra_headers={"Retry-After": str(exc.retry_after_s)},
                )
                return
            except SearchBusyError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.TOO_MANY_REQUESTS)
                return
            except (ValueError, ProviderNotConfiguredError) as exc:
                safe_msg = _sanitize_error_text(
                    sanitize_error_detail(exc, secrets=secrets_bag),
                    secrets_to_redact=secrets_bag,
                )
                self._send_json({"error": safe_msg}, status=HTTPStatus.BAD_REQUEST)
                return
            except Exception:  # noqa: BLE001
                self._send_json(
                    {"error": "Live search failed due to an internal server error."},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                return
            self._send_json(job, status=HTTPStatus.ACCEPTED)
            return

        try:
            kwargs: dict[str, Any] = {
                "query": query,
                "max_results": max_results,
                "max_candidates": max_candidates,
                "max_rounds": max_rounds,
                "timeout_s": timeout_s,
            }
            if ref_image is not None:
                kwargs["reference_image"] = ref_image
            if not enable_vision:
                kwargs["enable_vision_rerank"] = False
            if is_public or provider_arg != "openai" or model_str is not None or req_api_key:
                kwargs["provider"] = provider_arg
                kwargs["model"] = model_str
                kwargs["api_key"] = req_api_key or None
            if client_ip is not None:
                kwargs["client_ip"] = client_ip
            result = self.state.run_live(**kwargs)
        except RateLimitError as exc:
            self._send_json(
                {"error": str(exc)},
                status=HTTPStatus.TOO_MANY_REQUESTS,
                extra_headers={"Retry-After": str(exc.retry_after_s)},
            )
            return
        except SearchBusyError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.TOO_MANY_REQUESTS)
            return
        except (ValueError, ProviderNotConfiguredError) as exc:
            safe_msg = _sanitize_error_text(
                sanitize_error_detail(exc, secrets=secrets_bag),
                secrets_to_redact=secrets_bag,
            )
            self._send_json({"error": safe_msg}, status=HTTPStatus.BAD_REQUEST)
            return
        except Exception:  # noqa: BLE001
            self._send_json(
                {"error": "Live search failed due to an internal server error."},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return
        self._send_json(result)


def create_demo_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    use_magpie_oai: bool = False,
    sample_dir: Path | None = None,
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    model: str = DEFAULT_DEMO_MODEL,
    public_byok: bool = False,
    cors_origins: tuple[str, ...] | list[str] | None = None,
    trust_proxy: bool = False,
    max_concurrency: int | None = None,
    rate_limit_max: int = 10,
    rate_limit_window_s: float = 600.0,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer for local loopback demo or hardened --public-byok API mode."""
    if not public_byok and host.strip().lower() not in ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing non-loopback bind host {host!r}; local demo server is strictly loopback-only "
            f"({sorted(ALLOWED_LOOPBACK_HOSTS)}). Pass --public-byok to enable hardened public mode."
        )
    state = DemoState(
        use_magpie_oai=use_magpie_oai,
        sample_dir=sample_dir,
        fixtures_dir=fixtures_dir,
        model=model,
        public_byok=public_byok,
        cors_origins=cors_origins,
        trust_proxy=trust_proxy,
        max_concurrency=max_concurrency,
        rate_limit_max=rate_limit_max,
        rate_limit_window_s=rate_limit_window_s,
    )
    handler_cls = partial(_DemoHandler, state=state)
    return ThreadingHTTPServer((host, port), handler_cls)


def serve_demo(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    use_magpie_oai: bool = False,
    sample_dir: Path | None = None,
    model: str = DEFAULT_DEMO_MODEL,
    public_byok: bool = False,
    cors_origins: tuple[str, ...] | list[str] | None = None,
    trust_proxy: bool = False,
    max_concurrency: int | None = None,
    rate_limit_max: int = 10,
    rate_limit_window_s: float = 600.0,
) -> int:
    server = create_demo_server(
        host=host,
        port=port,
        use_magpie_oai=use_magpie_oai,
        sample_dir=sample_dir,
        model=model,
        public_byok=public_byok,
        cors_origins=cors_origins,
        trust_proxy=trust_proxy,
        max_concurrency=max_concurrency,
        rate_limit_max=rate_limit_max,
        rate_limit_window_s=rate_limit_window_s,
    )
    bound_host, bound_port = server.server_address[:2]
    mode_lbl = "public-byok" if public_byok else "local"
    print(
        f"Dalet Product Search Demo ({mode_lbl}) listening on http://{bound_host}:{bound_port} (Ctrl+C to stop)"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
