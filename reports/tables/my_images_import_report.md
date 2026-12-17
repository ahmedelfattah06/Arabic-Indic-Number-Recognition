# my-images Import Report

- Source: `my-images`
- Total files discovered: **330**
- Valid/confirmed isolated digits: **330**
- Corrupted or unreadable: **0**
- Exact duplicate images: **0**
- Complete-number/page images: **0** (the folder contains single-digit crops)
- Unlabeled/unclassified: **0**
- Writers: **3**

## Per writer

| Writer | Confirmed digits |
|---|---:|
| `writer_001` | 120 |
| `writer_002` | 110 |
| `writer_003` | 100 |

## Per digit

| Digit | Count |
|---|---:|
| ٠ | 33 |
| ١ | 33 |
| ٢ | 33 |
| ٣ | 33 |
| ٤ | 33 |
| ٥ | 33 |
| ٦ | 33 |
| ٧ | 33 |
| ٨ | 33 |
| ٩ | 33 |

## Rules applied

- Folder label is authoritative; filename label must agree.
- No model prediction is used as ground truth.
- Corrupted/blank/mismatched samples are marked `requires_review` and excluded.
- Original files are never modified or deleted.
- Annotation manifest: `data/raw/collected_samples/my_images_manifest.csv`
- Inventory: `reports/tables/my_images_inventory.csv`

## Contact sheets (local review only)

- `reports/figures/my_images_review/writer_001_contact_sheet.png`
- `reports/figures/my_images_review/writer_002_contact_sheet.png`
- `reports/figures/my_images_review/writer_003_contact_sheet.png`
