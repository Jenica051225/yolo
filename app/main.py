from __future__ import annotations

import time
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from app.core.config import Settings, get_settings
from app.db import Database
from app.models import DetectionJob
from app.schemas import (
    BoxResponse,
    DetectionHistoryItem,
    DetectionHistoryResponse,
    DetectionResponse,
    HealthResponse,
)
from app.services.inference import InferenceService
from app.services.repository import create_completed_job, create_failed_job, list_jobs


ALLOWED_CONTENT_TYPES = {"image/jpeg": ".jpg", "image/png": ".png"}
IMAGE_FORMAT_CONTENT_TYPES = {"JPEG": "image/jpeg", "PNG": "image/png"}


def _output_url(output_dir: Path, file_path: str | Path | None) -> str | None:
    if file_path is None:
        return None
    return "/outputs/" + Path(file_path).resolve().relative_to(output_dir.resolve()).as_posix()


def _boxes(job: DetectionJob) -> list[BoxResponse]:
    return [BoxResponse.model_validate(box) for box in job.boxes]


def _history_item(settings: Settings, job: DetectionJob) -> DetectionHistoryItem:
    return DetectionHistoryItem(
        id=job.id,
        original_filename=job.original_filename,
        content_type=job.content_type,
        annotated_image_url=_output_url(settings.output_dir, job.annotated_path),
        model_path=job.model_path,
        latency_ms=job.latency_ms,
        status=job.status,
        error_message=job.error_message,
        created_at=job.created_at,
        updated_at=job.updated_at,
        boxes=_boxes(job),
    )


def _validate_image(content: bytes, content_type: str) -> None:
    if not content:
        raise HTTPException(status_code=422, detail="Image upload is empty")
    try:
        with Image.open(BytesIO(content)) as image:
            actual_content_type = IMAGE_FORMAT_CONTENT_TYPES.get(image.format or "")
            image.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Image upload is not decodable") from exc
    if actual_content_type != content_type:
        raise HTTPException(status_code=422, detail="Image content does not match declared content type")


def create_app(
    *, settings: Settings | None = None, inference_service: InferenceService | object | None = None
) -> FastAPI:
    settings = settings or get_settings()
    database = Database(settings.database_url)
    service = inference_service or InferenceService(
        settings.model_path, settings.confidence_threshold
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        settings.output_dir.mkdir(parents=True, exist_ok=True)
        database.create_schema()
        try:
            yield
        finally:
            database.engine.dispose()

    app = FastAPI(title="Industrial Defect Detection API", lifespan=lifespan)
    app.state.settings = settings
    app.state.database = database
    app.state.inference_service = service
    app.mount(
        "/outputs/annotated",
        StaticFiles(directory=settings.output_dir / "annotated", check_dir=False),
        name="annotated-outputs",
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse | JSONResponse:
        result = HealthResponse(database=database.is_ready(), model=settings.model_path.is_file())
        if result.database and result.model:
            return result
        return JSONResponse(status_code=503, content=result.model_dump())

    @app.post("/api/v1/detections", response_model=DetectionResponse, status_code=201)
    async def create_detection(file: UploadFile = File(...)) -> DetectionResponse:
        content_type = file.content_type or ""
        if content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(status_code=415, detail="Only JPEG and PNG uploads are supported")

        payload = await file.read(settings.max_upload_bytes + 1)
        if len(payload) > settings.max_upload_bytes:
            raise HTTPException(status_code=422, detail="Image upload exceeds maximum size")
        _validate_image(payload, content_type)

        original_filename = Path(file.filename or "upload").name
        token = uuid4().hex
        source_path = settings.output_dir / "uploads" / f"{token}{ALLOWED_CONTENT_TYPES[content_type]}"
        annotated_path = settings.output_dir / "annotated" / f"{token}.png"
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_bytes(payload)

        started_at = time.perf_counter()
        try:
            result = service.infer(source_path, annotated_path)
        except Exception:
            latency_ms = (time.perf_counter() - started_at) * 1000
            with database.session() as session:
                create_failed_job(
                    session,
                    original_filename=original_filename,
                    content_type=content_type,
                    source_path=str(source_path),
                    model_path=str(settings.model_path),
                    latency_ms=latency_ms,
                )
            raise HTTPException(status_code=500, detail="Inference failed") from None

        latency_ms = (time.perf_counter() - started_at) * 1000
        with database.session() as session:
            job = create_completed_job(
                session,
                original_filename=original_filename,
                content_type=content_type,
                source_path=str(source_path),
                annotated_path=str(annotated_path),
                model_path=result.model_path,
                latency_ms=latency_ms,
                boxes=result.boxes,
            )
            return DetectionResponse(
                id=job.id,
                status=job.status,
                model_path=job.model_path,
                latency_ms=job.latency_ms or 0.0,
                annotated_image_url=_output_url(settings.output_dir, job.annotated_path) or "",
                detection_count=len(job.boxes),
                boxes=_boxes(job),
            )

    @app.get("/api/v1/detections", response_model=DetectionHistoryResponse)
    def detection_history(
        page: int = Query(default=1, ge=1), page_size: int = Query(default=20, ge=1, le=100)
    ) -> DetectionHistoryResponse:
        with database.session() as session:
            jobs, total = list_jobs(session, page=page, page_size=page_size)
            return DetectionHistoryResponse(
                items=[_history_item(settings, job) for job in jobs],
                page=page,
                page_size=page_size,
                total=total,
            )

    return app


app = create_app()
