# V6 Size & Fit: data types and formatting

This clarifies the attached implemented schema; it does not introduce another renderer or
change the simulated V5 reference UI. It applies to both `sections` and `common_sections`.

| Destination | Contract representation | Formatting and placement |
| --- | --- | --- |
| Fit advice | `size_and_fit.groups[id=fit_notes].blocks`: paragraph blocks with a string `text` | Plain prose only, one meaningful note per block; never Markdown table rows, HTML tables, separator lines, chart captions, or flattened numeric cells. |
| Measurements | Measurement row blocks with `source_measurement` | `value`, `min`, and `max` are JSON numbers or null, with the schema-defined unit, subject, optional string method, and exact option scope; displayed value must agree with these facts. |
| Model information | `size_and_fit.models` | `height_cm` is a number or null; `worn_options` contains the supplied exact option names and values; no guessed model size or height. |
| Product chart | `size_and_fit.size_guide.tabs[].charts[]` | Use structured columns and rows or a supplied chart image, preserving the source and scope; never put the chart into fit-note paragraphs or a Fit specification value. |
| Descriptive Fit specification | The fixed `fit_type` row | A source-backed descriptive value such as “Oversized fit,” or the schema's unknown state; no table serialized into a string. |

## Chart shape

- `columns` is an array of string labels, with at least two columns for a table.
- `rows` is an array of rows whose cells are strings or null, preserving the source cells.
- Every row must have exactly as many cells as `columns`.
- `column_units`, `column_kinds`, and `column_size_systems` must each have exactly one
  element per column, including null where the schema permits it.
- Null means a missing value at that position: **do not remove null entries or shift later
  cells/metadata left**, either in supplier serialization or our API response processing.
- `row_options` has one entry per row and binds only supplied exact product options.
- Preserve source URL, observation time, notes, supplied chart image, and option scope.
- Do not repeat a unit in both its column label and `column_units`; do not put two units
  into one ambiguous measurement cell or silently convert/round source values.
- The app supplies its general guide; supplier product charts are added alongside it in
  the existing guide control, without new accordions or specification-style fit paragraphs.

## Zara regression case

The text `| Garment measurements (in / cm) | S | M | L |` and its separator/data rows
describe a table, not fit advice. Supplying them as paragraph strings makes literal pipe
characters possible in a plain-text component. Supply a correctly typed product chart
instead, and keep ordinary fit advice in its own paragraph fields.

If the source chart cannot be extracted reliably, retain that failure and its raw evidence in
provenance/field issues, mark the product chart absent, and do not substitute the raw table text
into fit advice. Do not invent the chart or copy the app's general chart into supplier data.

## Acceptance boundary

The attached schema checks field shapes; the backend semantic validator also checks chart
dimensions, metadata alignment, and measurement/display consistency. Neither should be
described as a complete semantic proof that every arbitrary string is suitable fit advice.
The plain-text/table placement rules above are explicit supplier acceptance requirements.

Verify the final serialized API response and the unchanged reference renderer as well as the
pre-serialization V6 object: supplier correctness does not excuse mapping, transport, or
rendering defects in our system. Preserve raw input and identify which layer changed it.
