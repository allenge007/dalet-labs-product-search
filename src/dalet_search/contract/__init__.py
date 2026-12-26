"""Stage 3 — Grounded IR, variant completeness verification, V6 assembly, and official validation."""

from dalet_search.contract.completeness import (
    extract_dom_option_controls,
    extract_jsonld_objects,
    reconcile_jsonld_completeness,
    reconcile_shopify_completeness,
)
from dalet_search.contract.ir import (
    AttributeIR,
    CompletenessProof,
    EvidencePointer,
    GroundedValue,
    ImageIR,
    MeasurementIR,
    OptionIR,
    OptionValueIR,
    ProductIR,
    RatingIR,
    VariantIR,
    verify_ir_grounding,
)
from dalet_search.contract.v6_assembler import assemble_v6_response
from dalet_search.contract.validation import (
    load_official_manifest,
    run_official_validator_cli,
    validate_v6_record,
)

__all__ = [
    "AttributeIR",
    "CompletenessProof",
    "EvidencePointer",
    "GroundedValue",
    "ImageIR",
    "MeasurementIR",
    "OptionIR",
    "OptionValueIR",
    "ProductIR",
    "RatingIR",
    "VariantIR",
    "assemble_v6_response",
    "extract_dom_option_controls",
    "extract_jsonld_objects",
    "load_official_manifest",
    "reconcile_jsonld_completeness",
    "reconcile_shopify_completeness",
    "run_official_validator_cli",
    "validate_v6_record",
    "verify_ir_grounding",
]
