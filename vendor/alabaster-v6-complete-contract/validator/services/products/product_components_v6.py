"""Presence contract for the approved visible components; absence is never implicit."""

import json
from pathlib import Path

MANIFEST = json.loads(Path(__file__).with_name("product_page_manifest_v6.json").read_text())
COMPONENTS = {section["id"]: section["components"] for section in MANIFEST["sections"]}


def content_status(section):
    """Return exact component presence; validators reject contradictory declarations."""
    kind = section["kind"]
    groups = section["groups"]
    blocks = [block for group in groups for block in group["blocks"]]
    has = {"images": any(block["type"] == "image" for block in blocks),
           "videos": any(block["type"] == "media" and block["media"]["type"] == "video"
                         for block in blocks)}
    if kind == "highlights":
        has["bullets"] = bool(blocks)
    elif kind == "size_and_fit":
        has.update({key: any(group["id"] == key and group["blocks"] for group in groups)
                    for key in ("measurements", "fit_notes")})
        has["models"] = bool(section.get("models"))
        guide = section.get("size_guide")
        has["size_guide"] = bool(guide and guide["tabs"] and not guide["hidden"])
    elif kind == "brand":
        has.update(stories=any(group["kind"] == "story" for group in groups),
                   collections=any(group["kind"] == "collection" for group in groups),
                   background_image=bool(section.get("footer_blocks")))
    elif kind == "description":
        has["narrative"] = any(block["type"] in {
            "paragraph", "heading", "bullets", "numbered", "row", "link", "divider"}
                               for block in blocks)
    elif kind == "reviews":
        reviews = section.get("reviews") or {}
        data = reviews.get("data") or {}
        assets = reviews.get("assets") or {}
        has.update(rating=reviews.get("rating") is not None,
                   rating_count=data.get("rating_count") is not None
                       or (reviews.get("rating") or {}).get("review_count") is not None,
                   summary=data.get("summary") is not None,
                   images=any(item.get("role") == "review" for item in assets.get("images", [])),
                   videos=any(item.get("role") == "review" and item["type"] == "video"
                              for item in assets.get("media", [])),
                   written_reviews=bool(data.get("preview")))
    return {key: "provided" if has.get(key) else "missing" for key in COMPONENTS[kind]}


def valid_content_status(section):
    expected = content_status(section)
    supplied = section["content_status"]
    return supplied.keys() == expected.keys() and all(
        supplied[key] == "provided" if state == "provided"
        else supplied[key] in {"missing", "known_empty", "not_applicable"}
        for key, state in expected.items())
