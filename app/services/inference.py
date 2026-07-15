from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2


@dataclass(frozen=True, slots=True)
class InferenceBox:
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True, slots=True)
class InferenceResult:
    model_path: str
    boxes: list[InferenceBox]


class InferenceService:
    def __init__(self, model_path: Path, confidence_threshold: float) -> None:
        self.model_path = Path(model_path).resolve()
        self.confidence_threshold = confidence_threshold
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path))
        return self._model

    def infer(self, source_path: Path, annotated_path: Path) -> InferenceResult:
        result = self._get_model()(str(source_path), conf=self.confidence_threshold, verbose=False)[0]
        annotated_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(annotated_path), result.plot()):
            raise RuntimeError("Could not write annotated image")

        names = result.names
        boxes = [
            InferenceBox(
                class_id=int(box.cls.item()),
                class_name=str(names[int(box.cls.item())]),
                confidence=float(box.conf.item()),
                x1=float(box.xyxy[0].tolist()[0]),
                y1=float(box.xyxy[0].tolist()[1]),
                x2=float(box.xyxy[0].tolist()[2]),
                y2=float(box.xyxy[0].tolist()[3]),
            )
            for box in result.boxes
        ]
        return InferenceResult(model_path=str(self.model_path), boxes=boxes)
