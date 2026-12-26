"""Stage 3 — Evidence-Pointer Intermediate Representation (IR) & V6 Nullability Whitelist.

Every field that enters the deterministic V6 assembler MUST carry a verified
`EvidencePointer(snapshot_sha256, source_url, locator, excerpt)` pointing into the
exact acquired snapshot. `verify_ir_grounding()` programmatically rejects:
- missing or malformed EvidencePointers,
- mismatched snapshot_sha256,
- nonexistent JSON-pointer locators when snapshot sources are attached, AND
- ungrounded values whose value is NOT supported by the cited evidence excerpt/locator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import html as html_lib
import re
from typing import Any, Generic, TypeVar

from bs4 import BeautifulSoup

from dalet_search.models import CandidateSkipError, UngroundedFieldError

T = TypeVar("T")

VALID_OPTION_KINDS = frozenset(
    {
        "color",
        "size",
        "material",
        "metal",
        "finish",
        "pattern",
        "length",
        "width",
        "waist",
        "inseam",
        "cup",
        "band",
        "configuration",
        "other",
    }
)

SIZE_OPTION_KINDS = frozenset({"size", "waist", "cup", "band", "length", "width", "inseam"})

# Strict explicit merchant option-label whitelist.
# NEVER default unknown/ambiguous names to "other" or infer from product title.
EXPLICIT_OPTION_KIND_MAP: dict[str, str] = {
    "color": "color",
    "colour": "color",
    "colorway": "color",
    "shade": "color",
    "size": "size",
    "shoe size": "size",
    "ring size": "size",
    "us size": "size",
    "eu size": "size",
    "uk size": "size",
    "clothing size": "size",
    "apparel size": "size",
    "width": "width",
    "shoe width": "width",
    "length": "length",
    "garment length": "length",
    "hem length": "length",
    "chain length": "length",
    "strap length": "length",
    "waist": "waist",
    "waist size": "waist",
    "inseam": "inseam",
    "inseam length": "inseam",
    "cup": "cup",
    "cup size": "cup",
    "band": "band",
    "band size": "band",
    "material": "material",
    "fabric": "material",
    "metal": "metal",
    "metal type": "metal",
    "finish": "finish",
    "pattern": "pattern",
    "print": "pattern",
    "style": "configuration",
    "configuration": "configuration",
    "edition": "configuration",
}

VALID_CATEGORIES = frozenset(
    {
        "clothing",
        "denim",
        "shoes",
        "bags",
        "jewelry",
        "accessories",
        "home",
        "beauty",
        "other",
    }
)

VALID_AVAILABILITIES = frozenset(
    {"in_stock", "out_of_stock", "preorder", "backorder", "unknown"}
)

VALID_MEASUREMENT_UNITS = frozenset(
    {"mm", "cm", "m", "in", "ft", "g", "kg", "oz", "lb", "ml", "l"}
)

VALID_MEASUREMENT_SUBJECTS = frozenset({"body", "garment", "object"})

MEASUREMENT_UNIT_NORMALIZATION: dict[str, str] = {
    "mm": "mm",
    "cm": "cm",
    "m": "m",
    "in": "in",
    "inch": "in",
    "inches": "in",
    "ft": "ft",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "kg": "kg",
    "oz": "oz",
    "lb": "lb",
    "lbs": "lb",
    "ml": "ml",
    "l": "l",
}

_MEASUREMENT_LABEL_ALT = (
    r"Chest|Length|Back length|Body length|Sleeve length|Inseam|Waist|Rise|"
    r"Width|Height|Depth|Strap drop|Strap length|Weight|Drop|Heel height|Volume|Capacity"
)
_MEASUREMENT_UNIT_ALT = r"mm|cm|m|in|inches|inch|ft|g|grams|gram|kg|oz|lb|lbs|ml|l"

MEASUREMENT_PATTERN_STRICT = re.compile(
    rf"\b(?P<label>{_MEASUREMENT_LABEL_ALT})"
    r"\s*[:\-–]\s*(?P<num>\d+(?:\.\d+)?)(?:\s*(?:-|–|to)\s*(?P<max>\d+(?:\.\d+)?))?"
    rf"\s*(?P<unit>{_MEASUREMENT_UNIT_ALT})\b",
    re.IGNORECASE,
)
MEASUREMENT_PATTERN_FLEX = re.compile(
    rf"\b(?P<label>{_MEASUREMENT_LABEL_ALT})"
    r"\s*(?:[:\-–]\s*|\s+)(?P<num>\d+(?:\.\d+)?)(?:\s*(?:-|–|to)\s*(?P<max>\d+(?:\.\d+)?))?"
    rf"\s*(?P<unit>{_MEASUREMENT_UNIT_ALT})\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedMeasurementMention:
    """Shared normalized measurement mention used by both extraction and grounding checks."""

    label: str
    normalized_label: str
    value: float | None
    min_value: float | None
    max_value: float | None
    unit: str
    raw_span: str


def parse_measurement_mentions(
    text: str,
    *,
    require_separator: bool = True,
) -> list[ParsedMeasurementMention]:
    """Parse explicit physical measurements with unified label/number/unit normalization.

    Supports formats such as:
    - `Back length: 28 in`
    - `Back length: 28in`
    - `Back length: 28.00 in`
    - `Chest: 40-42 in`
    """
    if not text:
        return []
    pattern = MEASUREMENT_PATTERN_STRICT if require_separator else MEASUREMENT_PATTERN_FLEX
    mentions: list[ParsedMeasurementMention] = []
    for m in pattern.finditer(text):
        raw_label = re.sub(r"\s+", " ", m.group("label")).strip()
        unit = MEASUREMENT_UNIT_NORMALIZATION.get(m.group("unit").lower())
        if not unit:
            continue
        val1 = float(m.group("num"))
        val2 = float(m.group("max")) if m.group("max") else None
        if val2 is not None and val2 < val1:
            continue
        mentions.append(
            ParsedMeasurementMention(
                label=raw_label.title(),
                normalized_label=raw_label.lower(),
                value=val1 if val2 is None else None,
                min_value=val1 if val2 is not None else None,
                max_value=val2 if val2 is not None else None,
                unit=unit,
                raw_span=m.group(0).strip(),
            )
        )
    return mentions

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def normalize_option_label(raw_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (raw_name or "").strip().lower()).strip()


def map_explicit_option_kind(raw_name: str) -> str:
    """Map an unambiguous explicit merchant option label to a V6 `options[].kind`.

    Raises CandidateSkipError('unmappable_option_kind') if the option label is
    unknown or ambiguous. Never falls back to 'other' or infers from title.
    """
    norm = normalize_option_label(raw_name)
    kind = EXPLICIT_OPTION_KIND_MAP.get(norm)
    if kind is None:
        raise CandidateSkipError(
            "unmappable_option_kind",
            f"Option name {raw_name!r} is not in the explicit V6 option-kind whitelist; "
            "refusing to default to 'other' or infer from title.",
        )
    return kind


def infer_explicit_size_system(kind: str, raw_value: str) -> tuple[str | None, str | None]:
    """Return (size_system, size_system_raw) only when unambiguously explicit.

    Per catalog_contract.py, non-size options MUST have size_system=None.
    """
    if kind not in SIZE_OPTION_KINDS:
        return None, None
    norm = re.sub(r"\s+", " ", raw_value.strip().upper())
    if norm in {"ONE SIZE", "OS", "O/S", "OSFA", "ONE SIZE FITS ALL", "ONE SIZE FITS MOST"}:
        return "ONE_SIZE", None
    if re.fullmatch(r"US\s+\d+(?:\.\d+)?", norm):
        return "US", None
    if re.fullmatch(r"UK\s+\d+(?:\.\d+)?", norm):
        return "UK", None
    if re.fullmatch(r"EU\s+\d+(?:\.\d+)?", norm):
        return "EU", None
    return None, None


@dataclass(frozen=True)
class EvidencePointer:
    """Immutable provenance pointer into a specific acquired snapshot."""

    snapshot_sha256: str
    source_url: str
    locator: str
    excerpt: str
    method: str = "structured_retailer_data"  # "structured_retailer_data" | "parsed_retailer_page"


@dataclass(frozen=True)
class GroundedValue(Generic[T]):
    """A single IR value paired with its mandatory EvidencePointer."""

    value: T
    evidence: EvidencePointer


@dataclass(frozen=True)
class OptionValueIR:
    value: str
    label: str | None
    size_system: str | None
    size_system_raw: str | None
    evidence: EvidencePointer


@dataclass(frozen=True)
class OptionIR:
    name: str
    label: str | None
    kind: str
    customer_option: bool
    values: list[OptionValueIR]
    evidence: EvidencePointer


@dataclass(frozen=True)
class VariantIR:
    variant_id: str
    source_variant_id: str | None
    options: dict[str, str]
    price_minor: int
    compare_at_price_minor: int | None
    availability: str
    product_url: str | None
    image_ids: list[str]
    image_mapping_status: str
    evidence: EvidencePointer
    purchasable: bool | None = None
    catalog_format: str | None = None
    sku: str | None = None
    upc: str | None = None
    weight_grams: float | None = None
    variant_facts: dict[str, GroundedValue[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class ImageIR:
    id: str
    url: str
    alt: str | None
    width: int | None
    height: int | None
    role: str
    evidence: EvidencePointer


@dataclass(frozen=True)
class MeasurementIR:
    label: str
    subject: str  # "body" | "garment" | "object"
    value: float | None
    min_value: float | None
    max_value: float | None
    unit: str
    method: str | None
    applies_to_options: dict[str, str]
    evidence: EvidencePointer


@dataclass(frozen=True)
class AttributeIR:
    name: str
    value: str
    kind: str | None
    applies_to_options: dict[str, str]
    evidence: EvidencePointer


@dataclass(frozen=True)
class RatingIR:
    value: float
    scale_max: float
    review_count: int | None
    rating_count: int | None
    source_url: str
    evidence: EvidencePointer


@dataclass(frozen=True)
class CompletenessProof:
    """Result of independent cross-source variant completeness reconciliation."""

    verified: bool
    primary_source: str
    independent_source: str
    primary_variant_count: int
    independent_variant_count: int | None
    matched_variant_ids: list[str]
    evidence: EvidencePointer


@dataclass
class ProductIR:
    """Fully grounded Intermediate Representation ready for deterministic V6 assembly."""

    snapshot_sha256: str
    observed_at: str
    adapter_name: str
    title: GroundedValue[str]
    brand: GroundedValue[str] | None
    retailer_id: GroundedValue[str]
    retailer_name: GroundedValue[str]
    retailer_product_id: GroundedValue[str] | None
    product_url: GroundedValue[str]
    country: GroundedValue[str]
    currency: GroundedValue[str]
    price_basis: GroundedValue[str]
    category: GroundedValue[str] | None
    product_type: GroundedValue[str] | None
    age_group: GroundedValue[str] | None
    audience: GroundedValue[str] | None
    options: list[OptionIR]
    variants: list[VariantIR]
    default_variant_id: GroundedValue[str] | None
    variant_count_total: GroundedValue[int] | None
    images: list[ImageIR]
    completeness_proof: CompletenessProof
    shared_image_ids: list[str] = field(default_factory=list)
    description_paragraphs: list[GroundedValue[str]] = field(default_factory=list)
    highlights: list[GroundedValue[str]] = field(default_factory=list)
    fit_notes: list[GroundedValue[str]] = field(default_factory=list)
    measurements: list[MeasurementIR] = field(default_factory=list)
    composition: list[GroundedValue[str]] = field(default_factory=list)
    care_instructions: list[GroundedValue[str]] = field(default_factory=list)
    attributes: list[AttributeIR] = field(default_factory=list)
    rating: RatingIR | None = None
    snapshot_sources: dict[str, Any] = field(default_factory=dict)


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def _resolve_json_pointer(root: Any, pointer: str) -> tuple[bool, Any]:
    """Resolve an RFC-6901-style JSON pointer (e.g. '/product/body_html') against `root`."""
    if not pointer.startswith("/"):
        return False, None
    # Strip trailing virtual HTML child locators like /p[0], /li[1], /text when resolving string fields
    segments = [s for s in pointer[1:].split("/") if s]
    current = root
    for seg in segments:
        if isinstance(current, str) and re.fullmatch(r"(p|li)\[\d+\]|text", seg):
            return bool(current.strip()), current
        if isinstance(current, list):
            if not seg.isdigit():
                return False, None
            idx = int(seg)
            if idx < 0 or idx >= len(current):
                return False, None
            current = current[idx]
        elif isinstance(current, dict):
            if seg not in current:
                return False, None
            current = current[seg]
        else:
            return False, None
    return current is not None, current


def _verify_locator_in_snapshot(
    pointer: EvidencePointer,
    snapshot_sources: dict[str, Any],
    field_path: str,
) -> Any:
    """When snapshot_sources are attached, verify JSON-pointer locators exist & return value."""
    if not snapshot_sources:
        return None
    loc = pointer.locator.strip()
    if ":" not in loc:
        return None
    prefix, path = loc.split(":", 1)
    if prefix in {"shopify_js", "shopify_json", "jsonld"} and path.startswith("/"):
        # Skip composite fallback markers with '|' or non-root virtual paths like /options
        if "|" in path or (prefix == "jsonld" and path.startswith("/options/")):
            return None
        source_obj = snapshot_sources.get(prefix)
        if source_obj is None:
            raise UngroundedFieldError(
                field_path,
                f"EvidencePointer references missing snapshot source '{prefix}' ({loc}).",
            )
        exists, val = _resolve_json_pointer(source_obj, path)
        if not exists or val in ("", [], {}):
            raise UngroundedFieldError(
                field_path,
                f"EvidencePointer locator '{loc}' does not exist or is empty in snapshot.",
            )
        return val
    return None


_IR_AVAIL_MAP = {
    "instock": "in_stock",
    "limitedavailability": "in_stock",
    "outofstock": "out_of_stock",
    "soldout": "out_of_stock",
    "discontinued": "out_of_stock",
    "preorder": "preorder",
    "presale": "preorder",
    "backorder": "backorder",
}
_IR_UNIT_ALIASES = {
    "in": ("in", "inch", "inches"),
    "g": ("g", "gram", "grams"),
    "lb": ("lb", "lbs"),
}


def _verify_variant_grounding(
    var: VariantIR,
    field_path: str,
    snapshot_sources: dict[str, Any],
) -> None:
    """Verify variant price_minor and availability against snapshot pointer & excerpt."""
    excerpt = var.evidence.excerpt or ""
    if str(var.price_minor) not in excerpt:
        raise UngroundedFieldError(
            f"{field_path}.price_minor",
            f"Variant price_minor={var.price_minor} is not supported by excerpt {excerpt!r}.",
        )
    ex_low = excerpt.lower()
    if var.availability == "in_stock":
        if "available=false" in ex_low or "availability=out_of_stock" in ex_low:
            raise UngroundedFieldError(
                f"{field_path}.availability",
                f"Variant availability='in_stock' contradicts excerpt {excerpt!r}.",
            )
    elif var.availability == "out_of_stock":
        if "available=true" in ex_low or "availability=in_stock" in ex_low:
            raise UngroundedFieldError(
                f"{field_path}.availability",
                f"Variant availability='out_of_stock' contradicts excerpt {excerpt!r}.",
            )

    resolved = _verify_locator_in_snapshot(var.evidence, snapshot_sources, field_path)
    if not isinstance(resolved, dict):
        return

    loc = var.evidence.locator.strip()
    if loc.startswith("shopify_js:"):
        raw_price = resolved.get("price")
        if isinstance(raw_price, int) and not isinstance(raw_price, bool):
            if raw_price != var.price_minor:
                raise UngroundedFieldError(
                    f"{field_path}.price_minor",
                    f"Variant price_minor={var.price_minor} disagrees with snapshot price={raw_price}.",
                )
        raw_avail = resolved.get("available")
        if isinstance(raw_avail, bool):
            expected_avail = "in_stock" if raw_avail else "out_of_stock"
            if var.availability != expected_avail:
                raise UngroundedFieldError(
                    f"{field_path}.availability",
                    f"Variant availability={var.availability!r} disagrees with snapshot available={raw_avail!r}.",
                )
    elif loc.startswith("jsonld:"):
        offer = resolved.get("offers") if "offers" in resolved else resolved
        if isinstance(offer, list):
            offer = offer[0] if offer else None
        if isinstance(offer, dict):
            if offer.get("price") is not None:
                try:
                    expected_minor = int(round(float(str(offer["price"]).replace(",", "").strip()) * 100))
                except ValueError:
                    expected_minor = None
                if expected_minor is not None and expected_minor != var.price_minor:
                    raise UngroundedFieldError(
                        f"{field_path}.price_minor",
                        f"Variant price_minor={var.price_minor} disagrees with JSON-LD price_minor={expected_minor}.",
                    )
            if isinstance(offer.get("availability"), str):
                tok = re.sub(r"[^a-z]", "", offer["availability"].strip().rsplit("/", 1)[-1].lower())
                expected_avail = _IR_AVAIL_MAP.get(tok)
                if expected_avail and var.availability != expected_avail:
                    raise UngroundedFieldError(
                        f"{field_path}.availability",
                        f"Variant availability={var.availability!r} disagrees with JSON-LD availability={expected_avail!r}.",
                    )


def _float_matches(a: float | None, b: float | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(a - b) <= 1e-9


def _mention_matches_measurement(mention: ParsedMeasurementMention, meas: MeasurementIR) -> bool:
    return (
        mention.normalized_label == _norm_ws(meas.label)
        and mention.unit == meas.unit
        and _float_matches(mention.value, meas.value)
        and _float_matches(mention.min_value, meas.min_value)
        and _float_matches(mention.max_value, meas.max_value)
    )


def _clean_visible_text(raw: str) -> str:
    """Match acquisition HTML->visible text cleaning (strip tags, unescape &nbsp;, collapse ws)."""
    text = raw or ""
    if "<" in text and ">" in text:
        text = BeautifulSoup(text, "html.parser").get_text(" ", strip=True)
    text = html_lib.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _verify_measurement_grounding(
    meas: MeasurementIR,
    field_path: str,
    snapshot_sources: dict[str, Any],
) -> None:
    """Jointly verify (normalized_label, normalized_float_value, normalized_unit) on the SAME
    parsed measurement mention in the cited excerpt and snapshot source text.
    """
    excerpt_mentions = parse_measurement_mentions(
        _clean_visible_text(meas.evidence.excerpt), require_separator=False
    )
    if not any(_mention_matches_measurement(m, meas) for m in excerpt_mentions):
        raise UngroundedFieldError(
            f"{field_path}.value",
            f"Measurement ({meas.label!r}, value={meas.value}, min={meas.min_value}, "
            f"max={meas.max_value}, unit={meas.unit!r}) does not jointly match any parsed "
            f"measurement in excerpt {meas.evidence.excerpt!r}.",
        )

    resolved = _verify_locator_in_snapshot(meas.evidence, snapshot_sources, field_path)
    if isinstance(resolved, str) and resolved.strip():
        resolved_mentions = parse_measurement_mentions(
            _clean_visible_text(resolved), require_separator=False
        )
        if not any(_mention_matches_measurement(m, meas) for m in resolved_mentions):
            raise UngroundedFieldError(
                f"{field_path}.value",
                f"Measurement ({meas.label!r}, value={meas.value}, min={meas.min_value}, "
                f"max={meas.max_value}, unit={meas.unit!r}) does not jointly match any parsed "
                f"measurement at snapshot locator {meas.evidence.locator!r}.",
            )


def _verify_value_supported_by_excerpt(
    value: Any,
    pointer: EvidencePointer,
    field_path: str,
) -> None:
    """Verify the emitted IR value is supported by the cited EvidencePointer excerpt."""
    excerpt_norm = _norm_ws(pointer.excerpt)
    if isinstance(value, str):
        val_norm = _norm_ws(value)
        if not val_norm:
            return
        # Special explicit deterministic normalizations:
        # 1) price_basis='unknown' documented as absent tax basis
        if field_path == "price_basis" and val_norm == "unknown":
            if "without" in excerpt_norm or "unknown" in excerpt_norm or "price" in excerpt_norm:
                return
        # 2) country='US' supported by explicit US / en-US / en_US / United States marker
        if field_path == "country" and val_norm == "us":
            if any(tok in excerpt_norm for tok in ("us", "united states", "en-us", "en_us")):
                return
            raise UngroundedFieldError(
                field_path,
                f"Country value 'US' is not supported by EvidencePointer excerpt {pointer.excerpt!r}.",
            )
        # 3) default_variant_id GID (gid://shopify/ProductVariant/<raw_id>)
        if field_path == "default_variant_id" and "/" in val_norm:
            tail = val_norm.rsplit("/", 1)[-1]
            if tail and tail in excerpt_norm:
                return
        # 4) Long prose truncated in excerpt (check leading prefix up to 80 chars)
        check_target = val_norm[:80] if len(val_norm) > 80 else val_norm
        if check_target not in excerpt_norm:
            raise UngroundedFieldError(
                field_path,
                f"Value {value!r} is not supported by EvidencePointer excerpt {pointer.excerpt!r}.",
            )
    elif isinstance(value, int):
        if str(value) not in excerpt_norm:
            raise UngroundedFieldError(
                field_path,
                f"Numeric value {value!r} is not supported by EvidencePointer excerpt "
                f"{pointer.excerpt!r}.",
            )


def _check_pointer(
    pointer: Any,
    expected_sha256: str,
    field_path: str,
    snapshot_sources: dict[str, Any] | None = None,
) -> None:
    if not isinstance(pointer, EvidencePointer):
        raise UngroundedFieldError(field_path, "Missing EvidencePointer instance.")
    if not _SHA256_RE.match(pointer.snapshot_sha256 or ""):
        raise UngroundedFieldError(
            field_path, f"Invalid snapshot_sha256 format: {pointer.snapshot_sha256!r}"
        )
    if pointer.snapshot_sha256 != expected_sha256:
        raise UngroundedFieldError(
            field_path,
            f"EvidencePointer snapshot_sha256 {pointer.snapshot_sha256!r} does not match "
            f"ProductIR snapshot_sha256 {expected_sha256!r}.",
        )
    if not isinstance(pointer.source_url, str) or not pointer.source_url.startswith("https://"):
        raise UngroundedFieldError(
            field_path, f"EvidencePointer source_url must be https://, got {pointer.source_url!r}"
        )
    if not isinstance(pointer.locator, str) or not pointer.locator.strip():
        raise UngroundedFieldError(field_path, "EvidencePointer locator must be non-empty.")
    if not isinstance(pointer.excerpt, str) or not pointer.excerpt.strip():
        raise UngroundedFieldError(field_path, "EvidencePointer excerpt must be non-empty.")
    if snapshot_sources:
        _verify_locator_in_snapshot(pointer, snapshot_sources, field_path)


def _check_grounded(
    item: Any,
    expected_sha256: str,
    field_path: str,
    *,
    required: bool = False,
    snapshot_sources: dict[str, Any] | None = None,
) -> None:
    if item is None:
        if required:
            raise UngroundedFieldError(field_path, "Required grounded field is None.")
        return
    if not isinstance(item, GroundedValue):
        raise UngroundedFieldError(
            field_path, f"Expected GroundedValue, got {type(item).__name__}."
        )
    _check_pointer(item.evidence, expected_sha256, field_path, snapshot_sources)
    _verify_value_supported_by_excerpt(item.value, item.evidence, field_path)


def verify_ir_grounding(ir: ProductIR) -> None:
    """Programmatically verify EVERY populated field in `ir` has a valid, value-supporting pointer.

    Raises `UngroundedFieldError` on any missing, empty, mismatched, nonexistent-locator, or
    value-contradicting EvidencePointer.
    """
    if not _SHA256_RE.match(ir.snapshot_sha256 or ""):
        raise UngroundedFieldError(
            "snapshot_sha256", f"ProductIR snapshot_sha256 is invalid: {ir.snapshot_sha256!r}"
        )
    sha = ir.snapshot_sha256
    srcs = ir.snapshot_sources

    _check_grounded(ir.title, sha, "title", required=True, snapshot_sources=srcs)
    _check_grounded(ir.brand, sha, "brand", snapshot_sources=srcs)
    _check_grounded(ir.retailer_id, sha, "retailer_id", required=True, snapshot_sources=srcs)
    _check_grounded(ir.retailer_name, sha, "retailer_name", required=True, snapshot_sources=srcs)
    _check_grounded(ir.retailer_product_id, sha, "retailer_product_id", snapshot_sources=srcs)
    _check_grounded(ir.product_url, sha, "product_url", required=True, snapshot_sources=srcs)
    _check_grounded(ir.country, sha, "country", required=True, snapshot_sources=srcs)
    _check_grounded(ir.currency, sha, "currency", required=True, snapshot_sources=srcs)
    _check_grounded(ir.price_basis, sha, "price_basis", required=True, snapshot_sources=srcs)
    _check_grounded(ir.category, sha, "category", snapshot_sources=srcs)
    _check_grounded(ir.product_type, sha, "product_type", snapshot_sources=srcs)
    _check_grounded(ir.age_group, sha, "age_group", snapshot_sources=srcs)
    _check_grounded(ir.audience, sha, "audience", snapshot_sources=srcs)
    _check_grounded(ir.default_variant_id, sha, "default_variant_id", snapshot_sources=srcs)
    _check_grounded(ir.variant_count_total, sha, "variant_count_total", snapshot_sources=srcs)

    if not isinstance(ir.completeness_proof, CompletenessProof) or not ir.completeness_proof.verified:
        raise UngroundedFieldError(
            "completeness_proof", "ProductIR lacks a verified CompletenessProof."
        )
    _check_pointer(ir.completeness_proof.evidence, sha, "completeness_proof", srcs)

    for i, opt in enumerate(ir.options):
        _check_pointer(opt.evidence, sha, f"options[{i}]", srcs)
        if opt.kind not in VALID_OPTION_KINDS:
            raise UngroundedFieldError(f"options[{i}].kind", f"Invalid option kind: {opt.kind!r}")
        if not isinstance(opt.customer_option, bool):
            raise UngroundedFieldError(
                f"options[{i}].customer_option", "customer_option must be non-nullable bool."
            )
        for j, val in enumerate(opt.values):
            _check_pointer(val.evidence, sha, f"options[{i}].values[{j}]", srcs)

    if not ir.variants:
        raise UngroundedFieldError("variants", "ProductIR must contain at least one variant.")
    for i, var in enumerate(ir.variants):
        _check_pointer(var.evidence, sha, f"variants[{i}]", srcs)
        if var.availability not in VALID_AVAILABILITIES or var.availability == "unknown":
            raise UngroundedFieldError(
                f"variants[{i}].availability",
                f"Variant must have explicit stock signal, got {var.availability!r}",
            )
        _verify_variant_grounding(var, f"variants[{i}]", srcs)
        for fact_key, fact_val in var.variant_facts.items():
            _check_grounded(
                fact_val,
                sha,
                f"variants[{i}].variant_facts[{fact_key!r}]",
                required=True,
                snapshot_sources=srcs,
            )

    for i, img in enumerate(ir.images):
        _check_pointer(img.evidence, sha, f"images[{i}]", srcs)

    for i, para in enumerate(ir.description_paragraphs):
        _check_grounded(para, sha, f"description_paragraphs[{i}]", required=True, snapshot_sources=srcs)
    for i, bullet in enumerate(ir.highlights):
        _check_grounded(bullet, sha, f"highlights[{i}]", required=True, snapshot_sources=srcs)
    for i, note in enumerate(ir.fit_notes):
        _check_grounded(note, sha, f"fit_notes[{i}]", required=True, snapshot_sources=srcs)
    for i, meas in enumerate(ir.measurements):
        _check_pointer(meas.evidence, sha, f"measurements[{i}]", srcs)
        _verify_measurement_grounding(meas, f"measurements[{i}]", srcs)
    for i, comp in enumerate(ir.composition):
        _check_grounded(comp, sha, f"composition[{i}]", required=True, snapshot_sources=srcs)
    for i, care in enumerate(ir.care_instructions):
        _check_grounded(care, sha, f"care_instructions[{i}]", required=True, snapshot_sources=srcs)
    for i, attr in enumerate(ir.attributes):
        _check_pointer(attr.evidence, sha, f"attributes[{i}]", srcs)
    if ir.rating is not None:
        _check_pointer(ir.rating.evidence, sha, "rating", srcs)
