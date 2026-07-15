"""Train the NEU-DET detector and retain reproducibility evidence."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path
from time import perf_counter

import torch
import yaml
from ultralytics import YOLO


DEFAULT_MODEL = "yolo11n.pt"
DEFAULT_DATA = "configs/neu_det.yaml"
DEFAULT_DEVICE = "cuda:0"
DEFAULT_IMGSZ = 640
DEFAULT_BATCH = 4
DEFAULT_EPOCHS = 50
DEFAULT_SEED = 42
DEFAULT_WORKERS = 2


def resolve_cuda_device(device: str) -> str:
    """Validate a requested CUDA device without silently falling back to CPU."""
    if not device.startswith("cuda:"):
        return device

    suffix = device.removeprefix("cuda:")
    if not suffix.isdigit():
        raise RuntimeError(f"CUDA device must use the canonical cuda:<index> form, got {device!r}.")
    index = int(suffix)
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA was requested ({device}) but is unavailable. Install a CUDA-enabled PyTorch build "
            "and verify the NVIDIA driver; CPU fallback is disabled."
        )
    if index >= torch.cuda.device_count():
        raise RuntimeError(
            f"CUDA was requested ({device}) but only {torch.cuda.device_count()} CUDA device(s) are available."
        )
    return f"cuda:{index}"


def build_train_kwargs(
    *,
    data: str = DEFAULT_DATA,
    device: str = DEFAULT_DEVICE,
    imgsz: int = DEFAULT_IMGSZ,
    batch: int = DEFAULT_BATCH,
    epochs: int = DEFAULT_EPOCHS,
) -> dict[str, object]:
    """Build the complete Ultralytics training configuration."""
    return {
        "data": data,
        "device": device,
        "imgsz": imgsz,
        "batch": batch,
        "epochs": epochs,
        "seed": DEFAULT_SEED,
        "workers": DEFAULT_WORKERS,
        "project": str(Path("artifacts").resolve()),
        "name": "train",
        "exist_ok": True,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_dataset_manifest_path(data: str | Path) -> Path:
    """Resolve the manifest named by a dataset YAML without assuming NEU-DET."""
    data_path = Path(data).expanduser().resolve()
    default_data_path = Path(DEFAULT_DATA).resolve()
    if data_path == default_data_path:
        dataset_root = (data_path.parent / ".." / "data" / "neu_det").resolve()
    else:
        if not data_path.is_file():
            raise FileNotFoundError(f"Dataset YAML is missing: {data_path}")
        config = yaml.safe_load(data_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or not isinstance(config.get("path"), str) or not config["path"].strip():
            raise ValueError(
                f"Custom dataset YAML {data_path} must define a non-empty 'path' field "
                "to locate dataset_manifest.json."
            )
        configured_root = Path(config["path"]).expanduser()
        dataset_root = (
            configured_root.resolve()
            if configured_root.is_absolute()
            else (data_path.parent / configured_root).resolve()
        )

    manifest_path = dataset_root / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest is missing: {manifest_path}")
    return manifest_path


def dataset_manifest_sha256(data: str | Path) -> str:
    """Hash the manifest belonging to the selected dataset YAML."""
    return _sha256(resolve_dataset_manifest_path(data))


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _validation_metrics(metrics: object) -> dict[str, float]:
    results = getattr(metrics, "results_dict", {})
    return {f"validation_{key}": float(value) for key, value in results.items() if isinstance(value, (int, float))}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_cuda_device(args.device)
    train_kwargs = build_train_kwargs(
        data=args.data, device=device, imgsz=args.imgsz, batch=args.batch, epochs=args.epochs
    )
    manifest_hash = dataset_manifest_sha256(args.data)

    started = perf_counter()
    model = YOLO(DEFAULT_MODEL)
    results = model.train(**train_kwargs)
    elapsed_seconds = perf_counter() - started

    output_dir = Path("artifacts/train")
    best_model = output_dir / "weights" / "best.pt"
    if not best_model.is_file():
        raise FileNotFoundError(f"Ultralytics training completed without best weights: {best_model}")
    summary = {
        "package_versions": {"python": sys.version.split()[0], "torch": torch.__version__, "ultralytics": _version("ultralytics")},
        "gpu_name": torch.cuda.get_device_name(int(device.split(":", 1)[1])) if device.startswith("cuda:") else None,
        "training_config": {"model": DEFAULT_MODEL, **train_kwargs},
        "command": [sys.executable, *sys.argv],
        "dataset_manifest_sha256": manifest_hash,
        "best_model_relative_path": best_model.as_posix(),
        "elapsed_seconds": elapsed_seconds,
        "validation_metrics": _validation_metrics(results),
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
