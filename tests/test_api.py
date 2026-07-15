from __future__ import annotations

import base64
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings
from app.main import create_app
from app.models import DetectionBox, DetectionJob
from app.services.inference import InferenceBox, InferenceResult


PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N"
    "70a4AAAAAElFTkSuQmCC"
)


class FakeInferenceService:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path

    def infer(self, source_path: Path, annotated_path: Path) -> InferenceResult:
        annotated_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, annotated_path)
        return InferenceResult(
            model_path=str(self.model_path),
            boxes=[
                InferenceBox(
                    class_id=2,
                    class_name="patches",
                    confidence=0.91,
                    x1=1.0,
                    y1=2.0,
                    x2=11.0,
                    y2=12.0,
                )
            ],
        )


class FailingInferenceService(FakeInferenceService):
    def infer(self, source_path: Path, annotated_path: Path) -> InferenceResult:
        raise RuntimeError("GPU internal details must not be exposed")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    model_path = tmp_path / "best.pt"
    model_path.write_bytes(b"fake model")
    return Settings(
        database_url=f"sqlite:///{tmp_path / 'api.sqlite3'}",
        model_path=model_path,
        output_dir=tmp_path / "outputs",
        confidence_threshold=0.25,
        max_upload_bytes=1024 * 1024,
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    app = create_app(
        settings=settings,
        inference_service=FakeInferenceService(settings.model_path),
    )
    with TestClient(app) as test_client:
        yield test_client


def _upload(client: TestClient, filename: str = "sample.png"):
    return client.post(
        "/api/v1/detections",
        files={"file": (filename, PNG_BYTES, "image/png")},
    )


def _persisted_jobs(settings: Settings) -> list[DetectionJob]:
    engine = create_engine(settings.database_url)
    with Session(engine) as session:
        return list(
            session.scalars(
                select(DetectionJob)
                .options(selectinload(DetectionJob.boxes))
                .order_by(DetectionJob.id)
            )
        )


def test_health_reports_ready_database_and_model(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"database": True, "model": True}


def test_rejects_unsupported_mime_without_persisting_job(
    client: TestClient, settings: Settings
) -> None:
    response = client.post(
        "/api/v1/detections",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )

    assert response.status_code == 415
    assert _persisted_jobs(settings) == []


def test_rejects_empty_image_before_calling_model(client: TestClient, settings: Settings) -> None:
    response = client.post(
        "/api/v1/detections",
        files={"file": ("empty.png", b"", "image/png")},
    )

    assert response.status_code == 422
    assert _persisted_jobs(settings) == []


def test_rejects_undecodable_image_before_calling_model(
    client: TestClient, settings: Settings
) -> None:
    response = client.post(
        "/api/v1/detections",
        files={"file": ("invalid.png", b"not a PNG", "image/png")},
    )

    assert response.status_code == 422
    assert _persisted_jobs(settings) == []


def test_rejects_png_payload_declared_as_jpeg(client: TestClient, settings: Settings) -> None:
    response = client.post(
        "/api/v1/detections",
        files={"file": ("disguised.jpg", PNG_BYTES, "image/jpeg")},
    )

    assert response.status_code == 422
    assert _persisted_jobs(settings) == []


def test_rejects_oversize_image_before_calling_model(client: TestClient, settings: Settings) -> None:
    settings.max_upload_bytes = len(PNG_BYTES) - 1

    response = _upload(client)

    assert response.status_code == 422
    assert _persisted_jobs(settings) == []


def test_successful_upload_returns_and_persists_fake_detection(
    client: TestClient, settings: Settings
) -> None:
    response = _upload(client)

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "completed"
    assert body["model_path"] == str(settings.model_path)
    assert body["latency_ms"] >= 0
    assert body["detection_count"] == 1
    assert body["annotated_image_url"].startswith("/outputs/")
    assert body["boxes"] == [
        {
            "class_id": 2,
            "class_name": "patches",
            "confidence": 0.91,
            "x1": 1.0,
            "y1": 2.0,
            "x2": 11.0,
            "y2": 12.0,
        }
    ]

    jobs = _persisted_jobs(settings)
    assert len(jobs) == 1
    assert jobs[0].id == body["id"]
    assert jobs[0].status == "completed"
    assert jobs[0].original_filename == "sample.png"
    assert jobs[0].model_path == str(settings.model_path)
    assert len(jobs[0].boxes) == 1
    assert jobs[0].boxes[0].class_name == "patches"
    assert (settings.output_dir / body["annotated_image_url"].removeprefix("/outputs/")).is_file()

    annotated_response = client.get(body["annotated_image_url"])
    assert annotated_response.status_code == 200
    assert annotated_response.content == PNG_BYTES


def test_history_response_does_not_expose_source_path(client: TestClient) -> None:
    assert _upload(client).status_code == 201

    response = client.get("/api/v1/detections")

    assert response.status_code == 200
    assert "source_path" not in response.json()["items"][0]


def test_static_outputs_only_serves_annotated_images(client: TestClient, settings: Settings) -> None:
    response = _upload(client)
    assert response.status_code == 201
    job = _persisted_jobs(settings)[0]

    assert client.get(response.json()["annotated_image_url"]).status_code == 200
    source_filename = Path(job.source_path).name
    assert client.get(f"/outputs/uploads/{source_filename}").status_code != 200


def test_database_level_delete_cascades_to_detection_boxes(client: TestClient) -> None:
    response = _upload(client)
    assert response.status_code == 201

    engine = client.app.state.database.engine
    with engine.begin() as connection:
        connection.execute(delete(DetectionJob).where(DetectionJob.id == response.json()["id"]))
        remaining_boxes = connection.scalar(select(func.count()).select_from(DetectionBox))

    assert remaining_boxes == 0


def test_history_is_newest_first_and_paged(client: TestClient) -> None:
    assert _upload(client, "first.png").status_code == 201
    second = _upload(client, "second.png")
    assert second.status_code == 201

    response = client.get("/api/v1/detections", params={"page": 1, "page_size": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["page"] == 1
    assert body["page_size"] == 1
    assert body["total"] == 2
    assert [item["original_filename"] for item in body["items"]] == ["second.png"]
    assert body["items"][0]["boxes"][0]["class_name"] == "patches"


def test_model_error_creates_persisted_failed_job(settings: Settings) -> None:
    app = create_app(
        settings=settings,
        inference_service=FailingInferenceService(settings.model_path),
    )
    with TestClient(app) as client:
        response = _upload(client, "broken.png")

    assert response.status_code == 500
    assert response.json()["detail"] == "Inference failed"
    jobs = _persisted_jobs(settings)
    assert len(jobs) == 1
    assert jobs[0].status == "failed"
    assert jobs[0].error_message == "Inference failed"
    assert jobs[0].boxes == []


def test_shutdown_releases_sqlite_database_file(settings: Settings) -> None:
    app = create_app(
        settings=settings,
        inference_service=FakeInferenceService(settings.model_path),
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

    database_file = Path(settings.database_url.removeprefix("sqlite:///"))
    database_file.unlink()
    assert not database_file.exists()
