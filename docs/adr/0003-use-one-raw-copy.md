# ADR-0003: Read only the outer `chest_xray/` copy of the raw archive

- **Status:** accepted
- **Date:** 2026-11-13
- **Step:** 1.4 (EDA)

## Context

The Kaggle archive unzips into `chest_xray/{train,val,test}`, a nested `chest_xray/chest_xray/{train,val,test}`
and `chest_xray/__MACOSX/` (macOS metadata). Reading everything would count every X-ray twice and could put
the same image in both training and test data (leakage).

Evidence (`python -m src.data.inventory`, compared by MD5 content fingerprint, not by name):

- All 5,856 images of the outer copy exist byte-identical, at the same place and with the same name, in the
  nested copy.
- The nested copy's only extra files are 8 `.DS_Store` files (macOS folder settings).
- `__MACOSX/` contains 5,871 metadata files, no X-rays.

## Decision

Read only `chest_xray/` (config key `data.raw_copy: chest_xray`). Keep the raw download untouched on disk:
we choose what to read, we do not delete or move raw files.

## Alternatives considered

- **Delete the nested copy and `__MACOSX/`**: saves 1.2 GB, but modifies the raw data, which should stay
  exactly as downloaded (its hash will be tracked in step 1.5/1.6).
- **Read everything and deduplicate by MD5**: works, but hides the problem instead of stating it.

## Consequences

- All later code (inventory, EDA, split) filters on `data.raw_copy`.
- If a future dataset version changes the layout, the inventory shows it immediately.
