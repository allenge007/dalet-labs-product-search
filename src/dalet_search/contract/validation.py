"""Stage 3 — Official Untouched Vendor V6 Validator Integration & Module Attribution.

Invokes the untouched official validator files under `vendor/alabaster-v6-complete-contract/`
both in-process and via subprocess CLI (`validate_response.py`) without ever modifying them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

VENDOR_ROOT = (
    Path(__file__).resolve().parents[3] / "vendor" / "alabaster-v6-complete-contract"
)
OFFICIAL_VALIDATE_SCRIPT = VENDOR_ROOT / "validate_response.py"
OFFICIAL_RESPONSE_SCHEMA_PATH = VENDOR_ROOT / "scene-product-v6-response.schema.json"
OFFICIAL_MANIFEST_PATH = (
    VENDOR_ROOT / "validator" / "services" / "products" / "product_page_manifest_v6.json"
)

_CACHED_SCHEMA_VALIDATOR: Draft202012Validator | None = None
_CACHED_CATALOG_NATIVE_V6: Any = None
_CACHED_OBSERVATION_TIME: Any = None
_CACHED_MANIFEST: dict[str, Any] | None = None


def load_official_manifest() -> dict[str, Any]:
    global _CACHED_MANIFEST
    if _CACHED_MANIFEST is None:
        _CACHED_MANIFEST = json.loads(OFFICIAL_MANIFEST_PATH.read_text(encoding="utf-8"))
    return _CACHED_MANIFEST


def _ensure_vendor_imported() -> tuple[Draft202012Validator, Any, Any]:
    global _CACHED_SCHEMA_VALIDATOR, _CACHED_CATALOG_NATIVE_V6, _CACHED_OBSERVATION_TIME
    if _CACHED_SCHEMA_VALIDATOR is None:
        schema = json.loads(OFFICIAL_RESPONSE_SCHEMA_PATH.read_text(encoding="utf-8"))
        _CACHED_SCHEMA_VALIDATOR = Draft202012Validator(schema, format_checker=FormatChecker())
    if _CACHED_CATALOG_NATIVE_V6 is None or _CACHED_OBSERVATION_TIME is None:
        validator_dir = str(VENDOR_ROOT / "validator")
        if validator_dir not in sys.path:
            sys.path.insert(0, validator_dir)
        _CACHED_CATALOG_NATIVE_V6 = importlib.import_module("services.products.catalog_native_v6")
        _CACHED_OBSERVATION_TIME = importlib.import_module("services.products.observation_time")
    return _CACHED_SCHEMA_VALIDATOR, _CACHED_CATALOG_NATIVE_V6, _CACHED_OBSERVATION_TIME


@dataclass
class ValidationResult:
    """In-process official schema + semantic validation result."""

    passed: bool
    schema_errors: list[str] = field(default_factory=list)
    semantic_errors: list[str] = field(default_factory=list)
    module_attribution: dict[str, str] = field(default_factory=dict)

    @property
    def all_errors(self) -> list[str]:
        return [*self.schema_errors, *self.semantic_errors]


@dataclass
class SubprocessValidationResult:
    """Result from running `vendor/alabaster-v6-complete-contract/validate_response.py`."""

    returncode: int
    passed: bool
    results: list[dict[str, Any]]
    stdout: str
    stderr: str


def validate_v6_record(
    record: dict[str, Any],
    *,
    received_at: datetime | None = None,
) -> ValidationResult:
    """Run full Draft 2020-12 schema + official production semantic validator + clock check."""
    schema_validator, catalog_native_v6, observation_time = _ensure_vendor_imported()
    schema_errors: list[str] = []
    semantic_errors: list[str] = []

    for err in sorted(schema_validator.iter_errors(record), key=lambda e: str(list(e.path))):
        path = "/" + "/".join(map(str, err.path)) if err.path else "/"
        schema_errors.append(f"{path}: {err.message}")

    if not schema_errors:
        try:
            catalog_native_v6.validate(record)
        except Exception as exc:  # noqa: BLE001 - surface exact validator ContractError
            semantic_errors.append(str(exc))

    # Receipt clock check using vendor observation_time.py
    if not schema_errors and not semantic_errors:
        observed_str = record.get("observed_at")
        if isinstance(observed_str, str):
            try:
                obs_dt = datetime.fromisoformat(observed_str.replace("Z", "+00:00"))
                recv_dt = received_at or datetime.now(timezone.utc)
                if not observation_time.within_receipt_time(obs_dt, recv_dt):
                    semantic_errors.append(
                        f"observed_at {observed_str} exceeds receipt clock skew tolerance."
                    )
            except ValueError as exc:
                semantic_errors.append(f"Invalid observed_at timestamp: {exc}")

    passed = not schema_errors and not semantic_errors
    attribution = audit_v6_modules(record, schema_errors=schema_errors, semantic_errors=semantic_errors)
    return ValidationResult(
        passed=passed,
        schema_errors=schema_errors,
        semantic_errors=semantic_errors,
        module_attribution=attribution,
    )


def run_official_validator_cli(
    json_paths: list[Path],
    *,
    python_executable: str | None = None,
) -> SubprocessValidationResult:
    """Invoke the untouched `vendor/alabaster-v6-complete-contract/validate_response.py` CLI."""
    py = python_executable or sys.executable
    cmd = [py, str(OFFICIAL_VALIDATE_SCRIPT), *[str(p) for p in json_paths]]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    parsed_lines: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            parsed_lines.append(json.loads(line))
        except json.JSONDecodeError:
            parsed_lines.append({"raw": line})
    return SubprocessValidationResult(
        returncode=proc.returncode,
        passed=proc.returncode == 0,
        results=parsed_lines,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def audit_v6_modules(
    record: dict[str, Any],
    *,
    schema_errors: list[str],
    semantic_errors: list[str],
) -> dict[str, str]:
    """Per-V6-module pass/fail attribution for offline CI evaluation reports."""
    modules = {
        "envelope_identity": "pass",
        "options_contract": "pass",
        "variants_and_stock": "pass",
        "page_sections_order": "pass",
        "size_and_fit": "pass",
        "specifications": "pass",
        "media_gallery": "pass",
        "purchase_and_policies": "pass",
        "source_metadata": "pass",
        "common_selected_isolation": "pass",
    }
    combined = [*schema_errors, *semantic_errors]
    for msg in combined:
        low = msg.lower()
        if "/options" in low or "option" in low:
            modules["options_contract"] = "fail"
        elif "/variants" in low or "variant" in low or "availability" in low:
            modules["variants_and_stock"] = "fail"
        elif "size_and_fit" in low or "measurement" in low or "size_guide" in low:
            modules["size_and_fit"] = "fail"
        elif "specification" in low:
            modules["specifications"] = "fail"
        elif "media" in low or "/images" in low:
            modules["media_gallery"] = "fail"
        elif "purchase" in low:
            modules["purchase_and_policies"] = "fail"
        elif "source_metadata" in low:
            modules["source_metadata"] = "fail"
        elif "section" in low:
            modules["page_sections_order"] = "fail"
        else:
            modules["envelope_identity"] = "fail"

    # Explicit structural check on common vs selected isolation
    page = record.get("product_page_v6") if isinstance(record, dict) else None
    if isinstance(page, dict):
        variants = record.get("variants") or []
        if len(variants) > 1:
            # Check that color option with >1 distinct values doesn't leak into common specifications
            colors = {
                v.get("options", {}).get(o["name"])
                for o in record.get("options") or []
                if o.get("kind") == "color"
                for v in variants
                if isinstance(v, dict)
            }
            colors.discard(None)
            if len(colors) > 1:
                common_specs = next(
                    (s for s in page.get("common_sections") or [] if s.get("id") == "specifications"),
                    None,
                )
                if isinstance(common_specs, dict):
                    style_tab = next(
                        (g for g in common_specs.get("groups") or [] if g.get("id") == "style"),
                        None,
                    )
                    if isinstance(style_tab, dict):
                        color_row = next(
                            (b for b in style_tab.get("blocks") or [] if b.get("key") == "color"),
                            None,
                        )
                        if isinstance(color_row, dict) and color_row.get("status") == "known":
                            modules["common_selected_isolation"] = "fail"

    return modules
