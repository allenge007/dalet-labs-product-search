# V6 destination inventory

Source commit: `fbef79a0206f41d968ffe9461f7eb5ff12d157be`.

This inventory lists exact contract slots; REQUEST.md describes supplier obligations and UI ownership.

## Required root fields

`schema_version`, `item_code`, `selected_options`, `sections`, `common_sections`, `diagnostics`, `source_metadata`, `purchase`, `common_purchase`, `brand_logo`, `hero_media`, `common_hero_media`, `model_caption`, `common_model_caption`, `header_status`, `common_header_status`.

## Sections

| ID | Title | Region | Presentation | Component status slots |
| --- | --- | --- | --- | --- |
| `highlights` | Top highlights | details | stack | `bullets` |
| `size_and_fit` | Size & Fit | details | stack | `measurements`, `fit_notes`, `models`, `size_guide` |
| `specifications` | Product specifications | details | tabs | Fixed row statuses |
| `media` | Images and videos | details | gallery | `images`, `videos` |
| `brand` | About the Brand | explore | cards | `stories`, `images`, `videos`, `collections`, `background_image` |
| `description` | Product Description | explore | stack | `narrative`, `images`, `videos` |
| `reviews` | Customer reviews | reviews | stack | `rating`, `rating_count`, `summary`, `images`, `videos`, `written_reviews` |

## Fixed specification rows

All five tabs and all 36 positions are required; two keys intentionally appear in two tabs.

| Tab ID | Tab title | Field key | Label |
| --- | --- | --- | --- |
| `style` | Style | `color` | Color |
| `style` | Style | `fit_type` | Fit Type |
| `style` | Style | `style_name` | Style Name |
| `style` | Style | `neck_style` | Neck Style |
| `style` | Style | `sleeve_type` | Sleeve Type |
| `style` | Style | `shirt_form_type` | Shirt Form Type |
| `style` | Style | `collar_style` | Collar Style |
| `style` | Style | `pattern` | Pattern |
| `style` | Style | `top_style` | Top Style |
| `style` | Style | `seasons` | Seasons |
| `style` | Style | `cuff_type` | Cuff Type |
| `item_details` | Item details | `brand_name` | Brand Name |
| `item_details` | Item details | `model_name` | Model Name |
| `item_details` | Item details | `style_number` | Style Number |
| `item_details` | Item details | `unit_count` | Unit Count |
| `item_details` | Item details | `import_designation` | Import Designation |
| `item_details` | Item details | `upc` | UPC |
| `item_details` | Item details | `number_of_items` | Number of Items |
| `item_details` | Item details | `age_range_description` | Age Range Description |
| `item_details` | Item details | `manufacturer` | Manufacturer |
| `item_details` | Item details | `manufacturer_part_number` | Manufacturer Part Number |
| `item_details` | Item details | `best_sellers_rank` | Best Sellers Rank |
| `item_details` | Item details | `asin` | ASIN |
| `item_details` | Item details | `customer_reviews` | Customer Reviews |
| `features_specs` | Features & Specs | `fit_type` | Fit Type |
| `features_specs` | Features & Specs | `sleeve_length_description` | Sleeve Length Description |
| `features_specs` | Features & Specs | `fit_to_size_sentiment` | Fit to Size Sentiment |
| `materials_care` | Materials & Care | `material_type` | Material Type |
| `materials_care` | Materials & Care | `fabric_type` | Fabric Type |
| `materials_care` | Materials & Care | `product_care_instructions` | Product Care Instructions |
| `materials_care` | Materials & Care | `fabric_stretchability` | Fabric Stretchability |
| `materials_care` | Materials & Care | `apparel_fabric_weight_class` | Apparel Fabric Weight Class |
| `materials_care` | Materials & Care | `apparel_fabric_stretch` | Apparel Fabric Stretch |
| `measurements` | Measurements | `item_length_description` | Item Length Description |
| `measurements` | Measurements | `unit_count` | Unit Count |
| `measurements` | Measurements | `garment_size_country` | Garment Size Country |

Use `known`, `unknown`, or `not_applicable` status with the schema-defined value/reason/source references; extra supplied facts use permitted `extra_*` rows in these tabs.

## Selection semantics

`sections`, `purchase`, `hero_media`, `model_caption`, and `header_status` apply to `selected_options`; their `common_*` counterparts are the fallback for any different selection, including clearing the selection.

The backend must serve a matching selected snapshot for every supported selection; common content cannot recover missing variant-specific facts.
