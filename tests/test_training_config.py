import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import evaluate, train


class _Cuda:
    def __init__(self, *, available: bool, device_count: int) -> None:
        self._available = available
        self._device_count = device_count

    def is_available(self) -> bool:
        return self._available

    def device_count(self) -> int:
        return self._device_count


def test_requested_cuda_fails_on_cpu_only_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "torch", SimpleNamespace(cuda=_Cuda(available=False, device_count=0)))

    with pytest.raises(RuntimeError, match="CUDA"):
        train.resolve_cuda_device("cuda:0")


def test_requested_cuda_returns_canonical_device_when_index_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "torch", SimpleNamespace(cuda=_Cuda(available=True, device_count=1)))

    assert train.resolve_cuda_device("cuda:0") == "cuda:0"


def test_build_train_kwargs_contains_exact_global_defaults() -> None:
    kwargs = train.build_train_kwargs()

    assert kwargs == {
        "data": "configs/neu_det.yaml",
        "device": "cuda:0",
        "imgsz": 640,
        "batch": 4,
        "epochs": 50,
        "seed": 42,
        "workers": 2,
        "project": str(Path("artifacts").resolve()),
        "name": "train",
        "exist_ok": True,
    }


def test_evaluator_rejects_non_test_split() -> None:
    with pytest.raises(ValueError, match="test"):
        evaluate.validate_split("val")


def test_evaluation_kwargs_save_plots_under_metrics_test_predictions() -> None:
    kwargs = evaluate.build_evaluation_kwargs()

    assert kwargs["split"] == "test"
    assert kwargs["project"] == str(Path("metrics").resolve())
    assert kwargs["name"] == "test_predictions"
    assert kwargs["plots"] is True


def test_evaluator_rejects_data_config_other_than_neu_det(tmp_path: Path) -> None:
    other_data = tmp_path / "other_dataset.yaml"
    other_data.write_text("path: /tmp/other_dataset\n", encoding="utf-8")

    with pytest.raises(ValueError, match="configs/neu_det.yaml"):
        evaluate.build_evaluation_kwargs(data=str(other_data))


def test_evaluator_main_uses_fixed_data_config_without_data_cli_arg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    observed: dict[str, object] = {}

    class FakeYOLO:
        def __init__(self, model_path: str) -> None:
            observed["model_path"] = model_path

        def val(self, **kwargs: object) -> SimpleNamespace:
            observed["evaluation_kwargs"] = kwargs
            return SimpleNamespace(results_dict={})

    def fake_write_test_metrics(
        metrics: object,
        destination: Path,
        *,
        model_path: str,
        elapsed_seconds: float,
        config: dict[str, object],
    ) -> dict[str, object]:
        observed["metrics_destination"] = destination
        observed["config"] = config
        return {"split": "test"}

    monkeypatch.setattr(evaluate, "YOLO", FakeYOLO)
    monkeypatch.setattr(evaluate, "resolve_cuda_device", lambda device: device)
    monkeypatch.setattr(evaluate, "write_test_metrics", fake_write_test_metrics)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--checkpoint", str(checkpoint)])

    evaluate.main()

    assert observed["model_path"] == str(checkpoint)
    assert observed["evaluation_kwargs"] == {
        "data": "configs/neu_det.yaml",
        "device": "cuda:0",
        "imgsz": 640,
        "batch": 4,
        "split": "test",
        "project": str(Path("metrics").resolve()),
        "name": "test_predictions",
        "plots": True,
    }
    assert observed["config"] is not None
    assert observed["config"]["data"] == "configs/neu_det.yaml"
    assert observed["config"]["split"] == "test"


def test_training_manifest_path_uses_custom_yaml_path_field(tmp_path: Path) -> None:
    dataset_root = tmp_path / "custom_dataset"
    manifest = dataset_root / "dataset_manifest.json"
    manifest.parent.mkdir()
    manifest.write_text('{"dataset": "custom"}\n', encoding="utf-8")
    custom_data = tmp_path / "custom_dataset.yaml"
    custom_data.write_text(f"path: {dataset_root.as_posix()}\n", encoding="utf-8")

    assert train.resolve_dataset_manifest_path(custom_data) == manifest.resolve()
    assert train._sha256(train.resolve_dataset_manifest_path(custom_data)) == train._sha256(manifest)


def test_training_summary_hash_uses_custom_yaml_path_field(tmp_path: Path) -> None:
    dataset_root = tmp_path / "custom_dataset"
    manifest = dataset_root / "dataset_manifest.json"
    manifest.parent.mkdir()
    manifest.write_text('{"dataset": "custom"}\n', encoding="utf-8")
    custom_data = tmp_path / "custom_dataset.yaml"
    custom_data.write_text(f"path: {dataset_root.as_posix()}\n", encoding="utf-8")

    assert train.dataset_manifest_sha256(custom_data) == hashlib.sha256(manifest.read_bytes()).hexdigest()


@pytest.mark.parametrize("script", ["scripts/evaluate.py", "scripts/benchmark.py"])
def test_cli_scripts_run_from_repository_root(script: str) -> None:
    completed = subprocess.run(
        [sys.executable, script, "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr


def test_test_metric_json_is_labeled_test_without_validation_fields(tmp_path) -> None:
    metrics = SimpleNamespace(
        results_dict={
            "metrics/precision(B)": 0.4,
            "metrics/recall(B)": 0.5,
            "metrics/mAP50(B)": 0.6,
            "metrics/mAP50-95(B)": 0.3,
        }
    )
    destination = tmp_path / "test_metrics.json"

    payload = evaluate.write_test_metrics(
        metrics,
        destination,
        model_path="artifacts/train/weights/best.pt",
        elapsed_seconds=1.25,
        config={"split": "test"},
    )

    assert payload["split"] == "test"
    assert {"precision", "recall", "map50", "map50_95"}.issubset(payload)
    assert not any("validation" in key.lower() or "val_" in key.lower() for key in payload)
    assert json.loads(destination.read_text(encoding="utf-8")) == payload
