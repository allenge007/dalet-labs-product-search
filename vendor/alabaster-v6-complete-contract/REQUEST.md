# Complete native V6 response contract — for confirmation

Our earlier handoff specified `product_page_v6` precisely but left the surrounding product
response to be agreed. Scene then enforced inherited V5 envelope requirements during native
V6 ingestion. That integration-contract gap was on our side; this clarification closes it.
The attached schema records Scene's implemented acceptance contract, not a claim that all
of these outer-field requirements were already agreed with Alabaster.

Please confirm the **complete response** for
`GET /v2/products/{item_code}?format=scene-product-v6` against
`scene-product-v6-response.schema.json` and the included semantic validator.
Flag any unsupported requirement before changing the response, so both sides can agree on it.

The full schema embeds the existing, unchanged `product_page_v6` schema. It adds an explicit
outer boundary for identity, brand/title, market, options, variants, prices, availability,
gallery ownership and timestamps. It does not introduce UI sections or change the simulated
V5 reference. Metadata must never be rendered as additional narrative or accordions.

## The disputed fields

| Path | Presence/type | Meaning and missing behavior |
| --- | --- | --- |
| `variants[].purchasable` | Optional boolean | Preserved supplier metadata; Scene's content job does not use it to change checkout eligibility, stock, controls or rendering; omission is allowed, `null` is not. |
| `variants[].catalog_format` | Optional exact string `scene-product-v6` | Preserved format metadata; omission is allowed, `null` and other format tags are not. |
| `options[].label` | Required key, nonempty string or `null` | Source label when different from the exact checkout name; `null` uses that name. |
| `options[].kind` | Required enum, not nullable | Explicit role: `color`, `size`, `material`, `metal`, `finish`, `pattern`, `length`, `width`, `waist`, `inseam`, `cup`, `band`, `configuration`, or `other`. |
| `options[].customer_option` | Required boolean, not nullable | True for an actual shopper choice, including a singleton; false only for an internal fixed field with exactly one value; false is not an unknown or stock state. |

`kind: other` means a known role outside the listed kinds; it must not be used to pretend an
unknown role was established. If kind/customer-option semantics cannot be supplied reliably,
report that limitation for agreement. This version has no nullable/unknown representation
for those two fields; do not bulk-fill nulls or infer their values from a product title/image.
Every option retains its exact `name`, its nonempty typed `values`, and its variant associations.
Value-level `label`, `size_system`, and `size_system_raw` retain their nullable definitions.

Two observed outer-response variants illustrate the gap without assigning blame:

- Zara **Z1975 STRAIGHT LEG JEANS WITH PRESSED CREASE**, item
  `itm_00412d2e4a75fcc4f5c60b94bc06b66a21aedb8ddb25e5de6d9a9f0ba5a27f02`:
  its Size option includes the three metadata keys, but its Color option has only name/values.
- **Zelda Pebble Flap Small Shoulder Bag**, item
  `itm_013a6b8e8f3959edc3c334d3a8cc847e2ad1ca8248612723dbfe9ab8386f4cf5`:
  the Color option has only name/values; the unchanged response is included as a failing example.

## Validation and publication

Use Python 3.12+, install `requirements.txt`, then run:

```sh
python validate_response.py response.json
```

The command checks the full Draft 2020-12 schema with formats and the unchanged production
semantic validator copied into `validator/`. It checks exact option/variant/image references,
duplicate identities/combinations, observation consistency, selected-page binding, matching
page/envelope identity, product-specific chart structure, component statuses and review consistency.
It performs no supplier requests, database writes or response repairs. Passing is structural
and semantic conformance, not proof that every retailer fact is accurate or all copy is high quality.

Scene additionally checks current database identity, stable purchase IDs for the same option
combination, US/USD scope, receipt-clock tolerance, chronological content ordering and optimistic
concurrency before publication. Those database-dependent checks cannot be certified by the offline
command. An older or conflicting same-time response remains held even if its shape is valid.

The current bulk job publishes **content only**; it does not overwrite inventory, prices or
purchase eligibility. Native V6 bypasses the content adapter; V5 uses it and V4-only products retain
their existing renderer. A complete contract should still describe commerce metadata so a valid
page body is not confused with a complete usable product response.

## Page formatting and content ownership

Both page section arrays contain the same seven approved sections in order; all fixed tabs,
rows and component status keys remain present with the schema's missing/empty/inapplicable values.
Keep tables as typed charts, fit notes as plain paragraphs, and measurement values/units/scopes
separate; see `FORMATTING.md` and `destinations.md`. Do not serialize Markdown tables into fit
prose, repeat escaped HTML, or invent missing facts, placeholder sentences, retailer policies,
brand stories, model measurements or product-specific size guides.

Policies stay in purchase/common_purchase for the existing policy control; additional narrative
stays within Product Description. Supplier metadata does not create accordions. Shared brand,
selected-variant content and common fallback must retain their proper scope and provenance.

`examples/accepted-structure.json` is unchanged supplier output that passes the contract; it is
not a manually perfected product or a guarantee of source accuracy. The rejected example is also
unchanged. Synthetic changes used to test rejection stay in validation code, never supplier data.
Source commit and file hashes are recorded in `validation.json`.

This package has been prepared for the user to send; no message has been sent to Alabaster.
