from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class BoxResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionResponse(BaseModel):
    id: int
    status: str
    model_path: str
    latency_ms: float
    annotated_image_url: str
    detection_count: int
    boxes: list[BoxResponse]


class DetectionHistoryItem(BaseModel):
    id: int
    original_filename: str
    content_type: str
    source_path: str
    annotated_image_url: str | None
    model_path: str
    latency_ms: float | None
    status: str
    error_message: str | None
    created_at: datetime
    updated_at: datetime
    boxes: list[BoxResponse]


class DetectionHistoryResponse(BaseModel):
    items: list[DetectionHistoryItem]
    page: int
    page_size: int
    total: int


class HealthResponse(BaseModel):
    database: bool
    model: bool
