# Task 2 Report: deterministic NEU-DET YOLO data

## Implementation commit

- `710fab6 feat: prepare deterministic NEU-DET YOLO dataset`

## Red-test evidence

Before `scripts/prepare_dataset.py` existed, the required first test run was:

```text
pytest tests/test_prepare_dataset.py -v
collected 0 items / 1 error
ModuleNotFoundError: No module named 'scripts'
```

After discovering that the supplied source can contain secondary boxes of a different class, a new regression test was added. It failed because the parser rejected mixed-class boxes. The minimal correction preserves every known YOLO box and uses the primary (first) VOC object for the image-level stratification label.

## Files changed

- `scripts/prepare_dataset.py`: validates both NEU-DET source pairs, converts VOC annotations to normalized YOLO labels, performs deterministic class-stratified splits, copies files, hashes every image and label, writes the manifest, and clones the source only when absent.
- `configs/neu_det.yaml`: relative paths for train, validation, and test images plus the six fixed ordered names.
- `tests/test_prepare_dataset.py`: temporary-source tests for normalization, extensionless filenames, mixed boxes, validation errors, non-overlap/completeness, and deterministic manifests.

## Verification evidence

```text
pytest tests/test_prepare_dataset.py -v
6 passed in 0.93s

ruff check scripts/prepare_dataset.py tests/test_prepare_dataset.py
All checks passed!

python scripts/prepare_dataset.py --source-dir work/neu-det-source --output-dir data/neu_det
{"source_image_count": 1800, "split_counts": {"test": 180, "train": 1440, "val": 180}}
```

Independent manifest/file verification produced:

```json
{
  "hashes_ok": true,
  "image_counts": {"test": 180, "train": 1440, "val": 180},
  "label_counts": {"test": 180, "train": 1440, "val": 180},
  "manifest_sha256_entries": 3600,
  "overlap_free": true,
  "unique_images": 1800
}
```

Each of the six image-level strata has `240/30/30` train/val/test images.

## Exception handling

The preparer validates all XMLs before writing the output dataset. Missing source-pair directories or images, malformed XML, missing or invalid dimensions/fields, unknown classes, no objects, duplicate image names, and non-positive clipped boxes are accumulated into a detailed `ValueError` listing every rejected record; preparation aborts rather than emitting a partial dataset. The CLI additionally rejects a source count other than 1,800. Copying occurs in a staging directory and only replaces the target after a successful manifest write.
