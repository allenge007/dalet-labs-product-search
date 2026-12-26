"""Storefront snapshot parsers (Shopify, JSON-LD, shared HTML/DOM)."""

from __future__ import annotations

from dalet_search.acquisition.http import SnapshotBundle
from dalet_search.acquisition.parsers.html import (
    _detect_us_eligibility,
    _extract_region_codes,
    _jsonld_obj_matches_current_product,
)
from dalet_search.acquisition.parsers.jsonld import _parse_jsonld_snapshot
from dalet_search.acquisition.parsers.shopify import _parse_shopify_snapshot
from dalet_search.contract.ir import ProductIR


def parse_snapshot_to_ir(snapshot: SnapshotBundle) -> ProductIR:
    """Parse a live or fixture SnapshotBundle into a grounded ProductIR using public storefront adapters."""
    if snapshot.shopify_js is not None:
        return _parse_shopify_snapshot(snapshot)
    return _parse_jsonld_snapshot(snapshot)


__all__ = [
    "_detect_us_eligibility",
    "_extract_region_codes",
    "_jsonld_obj_matches_current_product",
    "_parse_jsonld_snapshot",
    "_parse_shopify_snapshot",
    "parse_snapshot_to_ir",
]
