import json
from pathlib import Path

import pytest
from PIL import Image

from scripts.prepare_dataset import parse_voc_annotation, prepare_dataset


CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


def _write_pair(root: Path, group: str, stem: str, class_name: str, *, filename: str | None = None,
                box: tuple[int, int, int, int] = (10, 20, 50, 60)) -> None:
    image_dir = root / ("IMAGES" if group == "train" else "Validation_Images")
    annotation_dir = root / ("ANNOTATIONS" if group == "train" else "Validation_Annotations")
    image_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 80), color="white").save(image_dir / f"{stem}.jpg")
    xml_filename = filename if filename is not None else f"{stem}.jpg"
    xmin, ymin, xmax, ymax = box
    (annotation_dir / f"{stem}.xml").write_text(
        f"""<annotation><filename>{xml_filename}</filename><size><width>100</width><height>80</height></size>
<object><name>{class_name}</name><bndbox><xmin>{xmin}</xmin><ymin>{ymin}</ymin><xmax>{xmax}</xmax><ymax>{ymax}</ymax></bndbox></object></annotation>""",
        encoding="utf-8",
    )


def _make_source(root: Path) -> None:
    for class_index, class_name in enumerate(CLASSES):
        for number in range(10):
            group = "train" if number < 5 else "validation"
            _write_pair(root, group, f"{class_index}_{number}", class_name)


def _manifest_membership(output_dir: Path) -> dict[str, set[str]]:
    return {
        split: {path.name for path in (output_dir / "images" / split).glob("*.jpg")}
        for split in ("train", "val", "test")
    }


def test_parses_voc_box_to_exact_normalized_yolo_numbers(tmp_path: Path) -> None:
    _write_pair(tmp_path, "train", "known", "crazing")

    record = parse_voc_annotation(tmp_path / "ANNOTATIONS" / "known.xml", tmp_path / "IMAGES")

    assert record.image_name == "known.jpg"
    assert record.yolo_lines == ["0 0.300000 0.500000 0.400000 0.500000"]


def test_extensionless_xml_filename_resolves_to_jpg(tmp_path: Path) -> None:
    _write_pair(tmp_path, "train", "extensionless", "inclusion", filename="extensionless")

    record = parse_voc_annotation(tmp_path / "ANNOTATIONS" / "extensionless.xml", tmp_path / "IMAGES")

    assert record.image_path.name == "extensionless.jpg"


def test_stratifies_by_primary_annotation_while_preserving_mixed_class_boxes(tmp_path: Path) -> None:
    _write_pair(tmp_path, "train", "crazing_mixed", "crazing")
    xml_path = tmp_path / "ANNOTATIONS" / "crazing_mixed.xml"
    xml_path.write_text(
        xml_path.read_text(encoding="utf-8").replace(
            "</annotation>",
            "<object><name>patches</name><bndbox><xmin>1</xmin><ymin>1</ymin>"
            "<xmax>11</xmax><ymax>11</ymax></bndbox></object></annotation>",
        ),
        encoding="utf-8",
    )

    record = parse_voc_annotation(xml_path, tmp_path / "IMAGES")

    assert record.class_name == "crazing"
    assert [line.split()[0] for line in record.yolo_lines] == ["0", "2"]


@pytest.mark.parametrize(
    ("class_name", "box", "message"),
    [
        ("unknown", (10, 20, 50, 60), "unknown class"),
        ("crazing", (50, 20, 50, 60), "non-positive clipped box"),
    ],
)
def test_rejects_unknown_class_and_invalid_box(tmp_path: Path, class_name: str,
                                               box: tuple[int, int, int, int], message: str) -> None:
    _write_pair(tmp_path, "train", "invalid", class_name, box=box)

    with pytest.raises(ValueError, match=message):
        parse_voc_annotation(tmp_path / "ANNOTATIONS" / "invalid.xml", tmp_path / "IMAGES")


def test_prepares_complete_non_overlapping_deterministic_splits(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    _make_source(source_dir)

    first_manifest = prepare_dataset(source_dir, tmp_path / "output-one", seed=42)
    second_manifest = prepare_dataset(source_dir, tmp_path / "output-two", seed=42)
    membership = _manifest_membership(tmp_path / "output-one")

    assert membership["train"].isdisjoint(membership["val"])
    assert membership["train"].isdisjoint(membership["test"])
    assert membership["val"].isdisjoint(membership["test"])
    assert len(set().union(*membership.values())) == 60
    assert first_manifest == second_manifest
    assert json.loads((tmp_path / "output-one" / "dataset_manifest.json").read_text(encoding="utf-8")) == first_manifest
