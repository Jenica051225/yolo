from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.models import DetectionBox, DetectionJob
from app.services.inference import InferenceBox


def create_completed_job(
    session: Session,
    *,
    original_filename: str,
    content_type: str,
    source_path: str,
    annotated_path: str,
    model_path: str,
    latency_ms: float,
    boxes: list[InferenceBox],
) -> DetectionJob:
    with session.begin():
        job = DetectionJob(
            original_filename=original_filename,
            content_type=content_type,
            source_path=source_path,
            annotated_path=annotated_path,
            model_path=model_path,
            latency_ms=latency_ms,
            status="completed",
        )
        session.add(job)
        session.flush()
        session.add_all(
            [
                DetectionBox(
                    job_id=job.id,
                    class_id=box.class_id,
                    class_name=box.class_name,
                    confidence=box.confidence,
                    x1=box.x1,
                    y1=box.y1,
                    x2=box.x2,
                    y2=box.y2,
                )
                for box in boxes
            ]
        )
    return job


def create_failed_job(
    session: Session,
    *,
    original_filename: str,
    content_type: str,
    source_path: str,
    model_path: str,
    latency_ms: float,
) -> DetectionJob:
    with session.begin():
        job = DetectionJob(
            original_filename=original_filename,
            content_type=content_type,
            source_path=source_path,
            model_path=model_path,
            latency_ms=latency_ms,
            status="failed",
            error_message="Inference failed",
        )
        session.add(job)
    return job


def list_jobs(session: Session, *, page: int, page_size: int) -> tuple[list[DetectionJob], int]:
    total = session.scalar(select(func.count()).select_from(DetectionJob)) or 0
    jobs = list(
        session.scalars(
            select(DetectionJob)
            .options(selectinload(DetectionJob.boxes))
            .order_by(DetectionJob.created_at.desc(), DetectionJob.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    )
    return jobs, total
