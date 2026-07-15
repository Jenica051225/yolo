"""Prepare the NEU-DET Pascal VOC annotations as a deterministic YOLO dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SOURCE_URL = "https://github.com/siddhartamukherjee/NEU-DET-Steel-Surface-Defect-Detection.git"
CLASS_MAPPING = {
    "crazing": 0,
    "inclusion": 1,
    "patches": 2,
    "pitted_surface": 3,
    "rolled-in_scale": 4,
    "scratches": 5,
}
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
SOURCE_PAIRS = (("IMAGES", "ANNOTATIONS"), ("Validation_Images", "Validation_Annotations"))


@dataclass(frozen=True)
class AnnotationRecord:
    image_path: Path
    image_name: str
    class_name: str
    yolo_lines: list[str]


def _value(element: ET.Element | None, field: str, xml_path: Path) -> str:
    if element is None or element.text is None or not element.text.strip():
        raise ValueError(f"{xml_path}: missing {field}")
    return element.text.strip()


def _integer(element: ET.Element | None, field: str, xml_path: Path) -> int:
    try:
        return int(_value(element, field, xml_path))
    except ValueError as exc:
        raise ValueError(f"{xml_path}: invalid integer {field}") from exc


def parse_voc_annotation(xml_path: Path, image_dir: Path) -> AnnotationRecord:
    """Parse one VOC XML annotation and return normalized YOLO label lines."""
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"{xml_path}: invalid XML: {exc}") from exc

    filename = _value(root.find("filename"), "filename", xml_path)
    image_name = filename if filename.lower().endswith(".jpg") else f"{filename}.jpg"
    image_path = image_dir / image_name
    if not image_path.is_file():
        raise ValueError(f"{xml_path}: missing image {image_path}")

    size = root.find("size")
    width = _integer(size.find("width") if size is not None else None, "width", xml_path)
    height = _integer(size.find("height") if size is not None else None, "height", xml_path)
    if width <= 0 or height <= 0:
        raise ValueError(f"{xml_path}: invalid image dimensions {width}x{height}")

    yolo_lines: list[str] = []
    objects = root.findall("object")
    if not objects:
        raise ValueError(f"{xml_path}: no object annotations")
    image_class: str | None = None
    for object_node in objects:
        class_name = _value(object_node.find("name"), "object name", xml_path)
        if class_name not in CLASS_MAPPING:
            raise ValueError(f"{xml_path}: unknown class {class_name!r}")
        if image_class is None:
            image_class = class_name
        box = object_node.find("bndbox")
        xmin = _integer(box.find("xmin") if box is not None else None, "xmin", xml_path)
        ymin = _integer(box.find("ymin") if box is not None else None, "ymin", xml_path)
        xmax = _integer(box.find("xmax") if box is not None else None, "xmax", xml_path)
        ymax = _integer(box.find("ymax") if box is not None else None, "ymax", xml_path)
        xmin, xmax = max(0, min(width, xmin)), max(0, min(width, xmax))
        ymin, ymax = max(0, min(height, ymin)), max(0, min(height, ymax))
        box_width, box_height = xmax - xmin, ymax - ymin
        if box_width <= 0 or box_height <= 0:
            raise ValueError(f"{xml_path}: non-positive clipped box")
        x_center = (xmin + xmax) / (2 * width)
        y_center = (ymin + ymax) / (2 * height)
        yolo_lines.append(
            f"{CLASS_MAPPING[class_name]} {x_center:.6f} {y_center:.6f} "
            f"{box_width / width:.6f} {box_height / height:.6f}"
        )
    return AnnotationRecord(image_path, image_name, image_class, yolo_lines)


def _read_records(source_dir: Path) -> list[AnnotationRecord]:
    records: list[AnnotationRecord] = []
    errors: list[str] = []
    seen_image_names: set[str] = set()
    for image_folder, annotation_folder in SOURCE_PAIRS:
        image_dir = source_dir / image_folder
        annotation_dir = source_dir / annotation_folder
        if not image_dir.is_dir() or not annotation_dir.is_dir():
            errors.append(f"missing source pair directories: {image_dir} and {annotation_dir}")
            continue
        for xml_path in sorted(annotation_dir.glob("*.xml")):
            try:
                record = parse_voc_annotation(xml_path, image_dir)
                if record.image_name in seen_image_names:
                    raise ValueError(f"{xml_path}: duplicate source image name {record.image_name}")
                seen_image_names.add(record.image_name)
                records.append(record)
            except ValueError as exc:
                errors.append(str(exc))
    if errors:
        raise ValueError("Dataset validation failed:\n" + "\n".join(errors))
    return records


def _stratified_splits(records: Iterable[AnnotationRecord], seed: int) -> dict[str, list[AnnotationRecord]]:
    by_class: dict[str, list[AnnotationRecord]] = {name: [] for name in CLASS_MAPPING}
    for record in records:
        by_class[record.class_name].append(record)
    splits = {split: [] for split in SPLIT_RATIOS}
    for offset, class_name in enumerate(CLASS_MAPPING):
        class_records = sorted(by_class[class_name], key=lambda record: record.image_name)
        random.Random(seed + offset).shuffle(class_records)
        count = len(class_records)
        train_count = int(count * SPLIT_RATIOS["train"])
        val_count = int(count * SPLIT_RATIOS["val"])
        splits["train"].extend(class_records[:train_count])
        splits["val"].extend(class_records[train_count : train_count + val_count])
        splits["test"].extend(class_records[train_count + val_count :])
    return splits


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_yaml(config_path: Path) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        "train: ../data/neu_det/images/train\n"
        "val: ../data/neu_det/images/val\n"
        "test: ../data/neu_det/images/test\n"
        "names:\n"
        "  0: crazing\n"
        "  1: inclusion\n"
        "  2: patches\n"
        "  3: pitted_surface\n"
        "  4: rolled-in_scale\n"
        "  5: scratches\n",
        encoding="utf-8",
    )


def prepare_dataset(source_dir: Path, output_dir: Path, *, seed: int = 42,
                    expected_source_count: int | None = None, config_path: Path | None = None) -> dict:
    """Validate, split, copy, and manifest a source checkout deterministically."""
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    records = _read_records(source_dir)
    if expected_source_count is not None and len(records) != expected_source_count:
        raise ValueError(f"expected {expected_source_count} image/XML pairs, found {len(records)}")
    splits = _stratified_splits(records, seed)
    if sum(len(items) for items in splits.values()) != len(records):
        raise RuntimeError("split assignment did not include every source image")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent))
    try:
        file_hashes: dict[str, str] = {}
        for split, split_records in splits.items():
            for kind in ("images", "labels"):
                (staging_dir / kind / split).mkdir(parents=True, exist_ok=True)
            for record in split_records:
                image_destination = staging_dir / "images" / split / record.image_name
                label_destination = staging_dir / "labels" / split / f"{Path(record.image_name).stem}.txt"
                shutil.copy2(record.image_path, image_destination)
                label_destination.write_text("\n".join(record.yolo_lines) + "\n", encoding="utf-8")
                file_hashes[image_destination.relative_to(staging_dir).as_posix()] = _sha256(image_destination)
                file_hashes[label_destination.relative_to(staging_dir).as_posix()] = _sha256(label_destination)
        manifest = {
            "source_url": SOURCE_URL,
            "source_image_count": len(records),
            "class_mapping": CLASS_MAPPING,
            "seed": seed,
            "ratios": SPLIT_RATIOS,
            "split_counts": {split: len(items) for split, items in splits.items()},
            "class_split_counts": {
                class_name: {split: sum(record.class_name == class_name for record in splits[split]) for split in splits}
                for class_name in CLASS_MAPPING
            },
            "sha256": dict(sorted(file_hashes.items())),
        }
        (staging_dir / "dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if output_dir.exists():
            shutil.rmtree(output_dir)
        shutil.move(str(staging_dir), str(output_dir))
        if config_path is not None:
            _write_yaml(config_path)
        return manifest
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def _clone_if_needed(source_dir: Path) -> None:
    if source_dir.exists():
        return
    source_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["git", "clone", "--depth", "1", SOURCE_URL, str(source_dir)], check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"failed to clone NEU-DET source into {source_dir}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("work/neu-det-source"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/neu_det"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    _clone_if_needed(args.source_dir)
    manifest = prepare_dataset(
        args.source_dir,
        args.output_dir,
        seed=args.seed,
        expected_source_count=1800,
        config_path=Path("configs/neu_det.yaml"),
    )
    print(json.dumps({"source_image_count": manifest["source_image_count"], "split_counts": manifest["split_counts"]}, sort_keys=True))


if __name__ == "__main__":
    main()
