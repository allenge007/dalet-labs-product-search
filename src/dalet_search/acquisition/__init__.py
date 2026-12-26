"""Stage 2 — Single-snapshot live HTTP acquisition and public storefront parsers."""

from dalet_search.acquisition.http import (
    MAX_REDIRECTS,
    USER_AGENT,
    LiveHttpFetcher,
    SnapshotBundle,
    _abort_transport_connections,
    _isolate_request_client,
    _start_request_watchdog,
    compute_snapshot_sha256,
)
from dalet_search.acquisition.parsers import (
    _detect_us_eligibility,
    _extract_region_codes,
    _jsonld_obj_matches_current_product,
    parse_snapshot_to_ir,
)

__all__ = [
    "LiveHttpFetcher",
    "MAX_REDIRECTS",
    "SnapshotBundle",
    "USER_AGENT",
    "_abort_transport_connections",
    "_detect_us_eligibility",
    "_extract_region_codes",
    "_isolate_request_client",
    "_jsonld_obj_matches_current_product",
    "_start_request_watchdog",
    "compute_snapshot_sha256",
    "parse_snapshot_to_ir",
]
