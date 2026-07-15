"""Measure detector inference latency without reporting dataset quality metrics."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from time import perf_counter

import torch
from ultralytics import YOLO

try:
    from scripts.train import DEFAULT_DEVICE, DEFAULT_IMGSZ, resolve_cuda_device
except ModuleNotFoundError:  # Direct execution: `python scripts/benchmark.py`.
    from train import DEFAULT_DEVICE, DEFAULT_IMGSZ, resolve_cuda_device


ITERATIONS = 20


def _synchronize(device: str) -> None:
    if device.startswith("cuda:"):
        torch.cuda.synchronize(int(device.split(":", 1)[1]))


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] if lower == upper else ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to a trained best.pt checkpoint.")
    parser.add_argument("--source", required=True, help="A JPEG or PNG test image.")
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_cuda_device(args.device)
    checkpoint = Path(args.checkpoint)
    source = Path(args.source)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint is missing: {checkpoint}")
    if not source.is_file():
        raise FileNotFoundError(f"Source image is missing: {source}")

    model = YOLO(str(checkpoint))
    model.predict(source=str(source), device=device, imgsz=args.imgsz, verbose=False)
    _synchronize(device)
    latencies_seconds: list[float] = []
    for _ in range(ITERATIONS):
        _synchronize(device)
        started = perf_counter()
        model.predict(source=str(source), device=device, imgsz=args.imgsz, verbose=False)
        _synchronize(device)
        latencies_seconds.append(perf_counter() - started)

    mean_seconds = statistics.fmean(latencies_seconds)
    payload = {
        "model_path": checkpoint.as_posix(),
        "source_image": source.as_posix(),
        "device": device,
        "imgsz": args.imgsz,
        "warmup_iterations": 1,
        "iterations": ITERATIONS,
        "mean_latency_ms": mean_seconds * 1000,
        "p50_latency_ms": _percentile(latencies_seconds, 0.50) * 1000,
        "p95_latency_ms": _percentile(latencies_seconds, 0.95) * 1000,
        "fps": 1 / mean_seconds,
        "command": [sys.executable, *sys.argv],
    }
    destination = Path("metrics/benchmark.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
