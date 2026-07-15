"""Evaluate a trained checkpoint exclusively against the held-out test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from ultralytics import YOLO

try:
    from scripts.train import DEFAULT_BATCH, DEFAULT_DATA, DEFAULT_DEVICE, DEFAULT_IMGSZ, resolve_cuda_device
except ModuleNotFoundError:  # Direct execution: `python scripts/evaluate.py`.
    from train import DEFAULT_BATCH, DEFAULT_DATA, DEFAULT_DEVICE, DEFAULT_IMGSZ, resolve_cuda_device


def validate_split(split: str) -> str:
    if split != "test":
        raise ValueError("Independent evaluation only permits split='test'; validation metrics are not test metrics.")
    return split


def validate_evaluation_data(data: str) -> str:
    """Keep independent evaluation bound to the registered NEU-DET config."""
    if Path(data).expanduser().resolve() != Path(DEFAULT_DATA).resolve():
        raise ValueError(
            f"Independent evaluation only permits {DEFAULT_DATA!r}; got {data!r}."
        )
    return DEFAULT_DATA


def build_evaluation_kwargs(
    *,
    data: str = DEFAULT_DATA,
    device: str = DEFAULT_DEVICE,
    imgsz: int = DEFAULT_IMGSZ,
    batch: int = DEFAULT_BATCH,
) -> dict[str, object]:
    """Build evaluation arguments that retain plots in the required metrics directory."""
    data = validate_evaluation_data(data)
    return {
        "data": data,
        "device": device,
        "imgsz": imgsz,
        "batch": batch,
        "split": "test",
        "project": str(Path("metrics").resolve()),
        "name": "test_predictions",
        "plots": True,
    }


def _metric_value(results: dict[str, object], key: str) -> float:
    try:
        return float(results[key])
    except KeyError as error:
        raise RuntimeError(f"Ultralytics returned no {key!r} metric; refusing to report an invented value.") from error


def build_test_metrics(metrics: object, *, model_path: str, elapsed_seconds: float, config: dict[str, object]) -> dict[str, object]:
    results = getattr(metrics, "results_dict", {})
    if not isinstance(results, dict):
        raise RuntimeError("Ultralytics returned an invalid metrics object.")
    return {
        "split": "test",
        "precision": _metric_value(results, "metrics/precision(B)"),
        "recall": _metric_value(results, "metrics/recall(B)"),
        "map50": _metric_value(results, "metrics/mAP50(B)"),
        "map50_95": _metric_value(results, "metrics/mAP50-95(B)"),
        "model_path": model_path,
        "elapsed_seconds": elapsed_seconds,
        "evaluation": config,
    }


def write_test_metrics(
    metrics: object,
    destination: Path,
    *,
    model_path: str,
    elapsed_seconds: float,
    config: dict[str, object],
) -> dict[str, object]:
    payload = build_test_metrics(metrics, model_path=model_path, elapsed_seconds=elapsed_seconds, config=config)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to a trained best.pt checkpoint.")
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--split", default="test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split = validate_split(args.split)
    device = resolve_cuda_device(args.device)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint is missing: {checkpoint}")

    evaluation_kwargs = build_evaluation_kwargs(data=DEFAULT_DATA, device=device, imgsz=args.imgsz, batch=args.batch)
    config: dict[str, object] = {"command": [sys.executable, *sys.argv], **evaluation_kwargs}
    started = perf_counter()
    model = YOLO(str(checkpoint))
    metrics = model.val(**evaluation_kwargs)
    elapsed_seconds = perf_counter() - started
    payload = write_test_metrics(
        metrics,
        Path("metrics/test_metrics.json"),
        model_path=checkpoint.as_posix(),
        elapsed_seconds=elapsed_seconds,
        config=config,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
