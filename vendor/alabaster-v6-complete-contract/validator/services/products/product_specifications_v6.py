"""The five specification destinations from the approved Amazon/Tracksmith reference."""

import json
from pathlib import Path
import re
from copy import deepcopy

from services.products.catalog_contract import require

REFERENCE = json.loads(Path(__file__).with_name("product_page_manifest_v6.json").read_text())[
    "specification_groups"]
GROUPS = {group["id"]: group["title"] for group in REFERENCE}
FIELDS = {group["id"]: {field["key"]: field["label"] for field in group["fields"]}
          for group in REFERENCE}
ALIASES = {
    "fabric": ["fabric_type"],
    "style code": ["style_number"],
    "neck": ["neck_style"], "neckline": ["neck_style"],
    "collar": ["collar_style"],
    "sleeves": ["sleeve_type"],
    "sleeve length": ["sleeve_type", "sleeve_length_description"],
    "fit": ["fit_type"],
    "fabric stretch": ["fabric_stretchability", "apparel_fabric_stretch"],
    "fabric weight": ["apparel_fabric_weight_class"],
}
ATTRIBUTE_GROUPS = {
    "style": "neckline|neck|sleeves|sleeve length|hem|hem detail|waistband|closure|trim|"
             "style|graphics",
    "features_specs": "pockets|lining|sheerness|nickel free|fair trade|pillowcase closure|"
                      "fitted sheet feature",
    "materials_care": "fabric stretch|fabric weight|body fabric weight|european flax certification|"
                      "oeko tex certified",
}


def normalized(value):
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def number_text(value):
    return str(int(value)) if value == int(value) else str(value)


def measurement_row(value):
    """Keep a typed source measurement's label, amount, unit and subject together."""
    amount = value.get("value")
    text = number_text(amount) if amount is not None else "–".join(
        number_text(value[key]) for key in ("min", "max") if value.get(key) is not None)
    return {"type": "row", "label": value["label"], "value": text,
            "unit": value["unit"], "subject": value.get("subject"),
            "method": value.get("method"), "source_measurement": deepcopy(value)} if text else None


def values(value, selected):
    """Format canonical facts exactly as the reference's specification-value renderer."""
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, bool):
        return ["Yes" if value else "No"]
    if isinstance(value, (int, float)):
        return [f"{value:g}"]
    if isinstance(value, list):
        if value and all(isinstance(item, dict) and "material" in item for item in value):
            parts = {}
            for item in value:
                amount = item.get("percentage")
                text = (f"{amount:g}% " if amount is not None else "") + item["material"]
                parts.setdefault(item.get("part") or "", []).append(text)
            return [(part + ": " if part else "") + ", ".join(texts)
                    for part, texts in parts.items()]
        return [text for item in value for text in values(item, selected)]
    if not isinstance(value, dict):
        return []
    if "name" in value and "values" in value:
        return values(selected.get(value["name"]), selected)
    if "name" in value and "value" in value:
        return values(value["value"], selected)
    if "scale_max" in value and "value" in value:
        count = value.get("review_count")
        return [f'{value["value"]:g} out of {value["scale_max"]:g} stars'
                + (f" ({count} reviews)" if count is not None else "")]
    if "material" in value:
        return values([value], selected)
    if "text" in value:
        return values(value["text"], selected)
    if value.get("type") in {"bullets", "numbered"}:
        return value["items"]
    if "label" in value and "unit" in value:
        block = measurement_row(value)
        if block:
            return [block["label"] + ": " + block["value"] + " " + block["unit"]
                    + (" (" + block["method"] + ")" if block["method"] else "")]
    if "worn_options" in value:
        return ([f'Model height: {value["height_cm"]:g} cm']
                if value.get("height_cm") is not None else []) + [
                    key + ": " + text for key, text in sorted(value["worn_options"].items())]
    if "content_blocks" in value:
        return values(value["content_blocks"], selected) + values(value.get("url"), selected)
    return []


class Specifications:
    def __init__(self, adapter):
        self.adapter = adapter
        self.rows = {key: [] for key in GROUPS}
        self.explicit_fields = set()
        self.claimed_references = set()
        self.claimed_attributes = []
        self.fields = {group: {key: {
            "type": "row", "key": key, "label": label, "status": "unknown", "value": None,
            "reason": "No explicit source value was mapped to this destination.",
            "unit": None, "subject": None, "source_refs": [],
        } for key, label in fields.items()} for group, fields in FIELDS.items()}

    def field(self, key, text, *, declared=None, status="known", reason=None, source_label=None,
              explicit=False, source_refs=()):
        destinations = [group for group, fields in FIELDS.items() if key in fields]
        if declared in destinations:
            destinations = [declared]
        for group in destinations:
            if (group, key) in self.explicit_fields and not explicit:
                continue
            if explicit:
                self.explicit_fields.add((group, key))
            entry = self.fields[group][key]
            for reference in source_refs:
                if reference not in entry["source_refs"]:
                    entry["source_refs"].append(deepcopy(reference))
            if status == "known" and text:
                existing = entry["value"].split("\n") if entry["status"] == "known" else []
                entry.update(status="known", value="\n".join(dict.fromkeys(existing + text)), reason=None)
            elif entry["status"] != "known":
                entry.update(status=status if status != "known" else "unknown", value=None,
                             reason=reason or "No value supplied for the current selection.")
            if source_label and source_label != entry["label"]:
                entry["source_label"] = source_label

    def extra(self, group, block):
        entry = {**block, "key": "extra_" + normalized(block["label"]).replace(" ", "_"),
                 "status": "known", "reason": None, "source_refs": block.get("source_refs", [])}
        existing = next((row for row in self.rows[group] if row["key"] == entry["key"]), None)
        if existing:
            if existing == entry:
                return
            # Distinct units/subjects must not be merged into an ambiguous text value.
            entry["key"] += "_" + str(len(self.rows[group]))
        self.rows[group].append(entry)

    def add(self, group, label, text, source_refs=()):
        if not text:
            return
        rows = self.rows[group]
        # Multiple canonical care/material references remain one labeled table row.
        previous = next((row for row in rows if row["label"] == label), None)
        if previous:
            existing = previous["value"].split("\n")
            added = [item for item in text if item not in existing]
            previous["value"] = "\n".join(existing + added)
            previous["source_refs"] += [ref for ref in source_refs
                                        if ref not in previous["source_refs"]]
        else:
            self.extra(group, {"type": "row", "label": label, "value": "\n".join(text),
                               "unit": None, "subject": None, "source_refs": list(source_refs)})

    def authored(self, section, path):
        declared = next((key for key, title in GROUPS.items()
                         if section.get("title") == title), None)
        for index, block in enumerate(section["blocks"]):
            location = f"{path}/blocks/{index}"
            if block["type"] == "specification_field":
                self.explicit(block, declared, location)
            elif block["type"] == "field_reference":
                self.reference(block, declared)
            else:
                text = values(block, self.adapter.page["selected_options"])
                require(text, "Unsupported V5 specification block at " + location)
                self.add(declared or "item_details", "Additional specifications", text,
                         [self.origin("content_sections", location, block, "typed_root")])

    def explicit(self, block, declared, path):
        adapter = self.adapter
        destinations = [key for key, fields in FIELDS.items() if block["key"] in fields]
        if not destinations:
            destinations = [declared or "item_details"]
        group = declared if declared in destinations else destinations[0]
        text = []
        for reference in block["references"]:
            resolved = reference.get("resolved_value")
            rendered = values(resolved, adapter.page["selected_options"])
            require(rendered or resolved in (None, [], {}, ""),
                    "V5 specification reference has no supported text representation: "
                    + reference["path"])
            text += rendered
            self.claim(reference)
        if block["key"] in FIELDS[group]:
            self.field(block["key"], text, declared=declared, status=block["status"],
                       reason=block["reason"], source_label=block["label"], explicit=True,
                       source_refs=[self.origin("content_sections", ref["path"],
                                                ref.get("resolved_value"), "explicit_key")
                                    for ref in block["references"]])
        else:
            self.rows[group].append({"type": "row", "key": "extra_" + block["key"],
                "label": block["label"], "status": block["status"],
                "value": "\n".join(text) if text else None, "reason": block["reason"],
                "unit": None, "subject": None, "source_refs": [
                    self.origin("content_sections", ref["path"], ref.get("resolved_value"),
                                "explicit_key") for ref in block["references"]]})

    def origin(self, module, path, value, rule):
        source = (self.adapter.page.get("record_sha256", "unknown") if module == "root"
                  else self.adapter.source(module))
        return {"source": source, "path": path,
                "rule": rule, "value": deepcopy(value)}

    def claim(self, reference):
        path = reference["path"]
        self.claimed_references.add((self.adapter.source("content_sections"), path))
        value = reference.get("resolved_attribute") or reference.get("resolved_value")
        if path.startswith("/attributes"):
            for attribute in value if isinstance(value, list) else [value]:
                if isinstance(attribute, dict) and "name" in attribute and "value" in attribute:
                    self.claimed_attributes.append((attribute["name"], attribute["value"]))

    def claimed(self, module, path, value=None):
        source = self.adapter.source(module)
        if any(source == snapshot and (path == root or path.startswith(root + "/"))
               for snapshot, root in self.claimed_references):
            return True
        return (module == "details" and path.startswith("/attributes/")
                and isinstance(value, dict)
                and (value.get("name"), value.get("value")) in self.claimed_attributes)

    def reference(self, block, declared=None):
        path, value = block["path"], block.get("resolved_value")
        paths = block.get("resolved_paths") or {}
        entries = [(path, block.get("resolved_attribute") or value)]
        if isinstance(value, list):
            sources = paths.get(path, [])
            entries = [(sources[index] if index < len(sources) else f"{path}/{index}", item)
                       for index, item in enumerate(value)]
        for source, item in entries:
            if self.claimed("content_sections", source):
                self.adapter.issue("specification_already_placed", "content_sections", source,
                                   "Canonical fact already has an explicit specification row",
                                   original=item)
                continue
            self.fact(item, "content_sections", source, declared)
        self.claim(block)

    def fact(self, value, module, path, declared=None):
        adapter = self.adapter
        root = path.split("/")[1]
        refs = [self.origin(module, path, value, "typed_root")]
        group, label = declared, None
        if root == "care_instructions":
            self.field("product_care_instructions", values(value, adapter.page["selected_options"]),
                       source_refs=refs)
            return
        elif root == "composition":
            self.field("material_type", values(value, adapter.page["selected_options"]), source_refs=refs)
            return
        elif root == "fit_notes":
            self.field("fit_type", values(value, adapter.page["selected_options"]), source_refs=refs)
            return
        elif isinstance(value, dict) and "name" in value and "value" in value:
            label = value["name"]
            name = normalized(label)
            canonical = {normalized(title): key for fields in FIELDS.values()
                         for key, title in fields.items()}
            keys = ALIASES.get(name, [canonical[name]] if name in canonical else [])
            if value.get("kind") in {"color", "pattern"}:
                keys = [value["kind"]]
            if keys:
                refs[0]["rule"] = "compatibility_alias" if name in ALIASES else "canonical_attribute"
                for key in keys:
                    self.field(key, values(value, adapter.page["selected_options"]),
                               source_label=label, source_refs=refs)
                return
            if not group:
                group = next((key for key, names in ATTRIBUTE_GROUPS.items()
                              if name in names.split("|")), None)
                if not group:
                    group = {"color": "style", "pattern": "style", "finish": "style",
                             "material": "materials_care"}.get(value.get("kind"), "item_details")
        if not group or not label:
            text = values(value, adapter.page["selected_options"])
            require(text, "Unsupported V5 specification reference at " + path)
            self.add(declared or "item_details", "Additional specifications", text,
                     source_refs=refs)
            return
        self.add(group, label, values(value, adapter.page["selected_options"]), source_refs=refs)

    def finish(self):
        adapter = self.adapter
        for key, value in [("brand_name", adapter.page.get("brand")),
                           ("age_range_description", adapter.value("sizing", "age_group")),
                           ("customer_reviews", adapter.value("rating"))]:
            if value is not None:
                self.field(key, values(value, adapter.page["selected_options"]), source_refs=[
                    self.origin("rating" if key == "customer_reviews" else "root" if key == "brand_name" else "sizing", "/" + {
                        "brand_name": "brand", "age_range_description": "age_group",
                        "customer_reviews": "rating"}[key], value, "typed_root")])
        for option in adapter.page.get("options", []):
            selected = adapter.page["selected_options"].get(option["name"])
            if selected and option["kind"] in {"color", "pattern"}:
                self.field(option["kind"], [selected], source_refs=[
                    self.origin("root", "/options", option, "selected_option")])
        for field in ("attributes", "composition", "care_instructions"):
            for path, value in adapter.entries("details", field):
                if not self.claimed("details", path, value):
                    self.fact(value, "details", path)
        # The fit display remains independent; only duplicate specification fallbacks
        # are consumed by an authored specification reference.
        for path, value in adapter.entries("sizing", "measurements"):
            if self.claimed("sizing", path):
                continue
            block = measurement_row(value)
            if block:
                self.extra("measurements", block)
        section = adapter.section("specifications")
        section["groups"] = [{"id": key, "title": title,
                              "blocks": [*self.fields[key].values(), *self.rows[key]]}
                             for key, title in GROUPS.items()]
        states = [adapter.module(name).get("state")
                  for name in ("details", "content_sections", "sizing")]
        section["state"] = ("stale" if "stale" in states
                            else "partial" if "partial" in states or any(
                                row["status"] != "known" for fields in self.fields.values()
                                for row in fields.values())
                            else "available")
