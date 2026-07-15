# 工业钢材表面缺陷检测平台 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible NEU-DET training, evaluation, and inference service project with real metrics.

**Architecture:** Dataset preparation converts Pascal VOC XML annotations into a deterministic YOLO split. Ultralytics trains and evaluates a lightweight detector; FastAPI loads the best exported checkpoint and persists inference jobs and prediction boxes through SQLAlchemy to MySQL.

**Tech Stack:** Python 3.12, PyTorch CUDA, Ultralytics, FastAPI, SQLAlchemy, MySQL 8, Docker Compose, pytest.

## Global Constraints

- Python runtime: 3.12 x64 virtual environment.
- Training device: `cuda:0` when available; fail fast when the requested GPU is unavailable.
- Model: `yolo11n.pt`, `imgsz=640`, `batch=4`, `epochs=50`, `seed=42`.
- Evaluation: never report validation metrics as test metrics.
- Generated datasets, weights, databases, images, and metric output are ignored by Git.

---

### Task 1: Bootstrap reproducible Python environment

**Files:**
- Create: `.gitignore`
- Create: `requirements.txt`
- Create: `requirements-dev.txt`
- Create: `config/.env.example`

- [ ] Add runtime and development dependencies, with CUDA PyTorch installed by a platform-specific command rather than in `requirements.txt`.
- [ ] Create a `.venv312` Python 3.12 environment and install dependencies.
- [ ] Run `python -c "import torch; assert torch.cuda.is_available()"` and record the device name.

### Task 2: Prepare deterministic NEU-DET YOLO data

**Files:**
- Create: `scripts/prepare_dataset.py`
- Create: `configs/neu_det.yaml`
- Test: `tests/test_prepare_dataset.py`

**Interfaces:**
- Produces `data/neu_det/images/{train,val,test}`, `data/neu_det/labels/{train,val,test}`, and `data/neu_det/dataset_manifest.json`.

- [ ] Write tests for VOC-to-YOLO conversion, class mapping, invalid boxes, and no split overlap.
- [ ] Implement the data downloader, XML conversion, stratified deterministic split, and manifest writer.
- [ ] Run the preparation script and test suite.

### Task 3: Train and evaluate the model

**Files:**
- Create: `scripts/train.py`
- Create: `scripts/evaluate.py`
- Create: `scripts/benchmark.py`
- Test: `tests/test_training_config.py`

**Interfaces:**
- Consumes `configs/neu_det.yaml` and produces `artifacts/train/weights/best.pt`, `metrics/test_metrics.json`, and `metrics/test_predictions/`.

- [ ] Test that training configuration rejects a CPU-only requested CUDA run and that test evaluation uses the `test` split.
- [ ] Implement training, independent evaluation, JSON metric extraction, and CPU/GPU inference benchmark scripts.
- [ ] Run training, then evaluate only `split=test`; retain all raw artifacts.

### Task 4: Build inference API with persistent results

**Files:**
- Create: `app/main.py`
- Create: `app/core/config.py`
- Create: `app/db.py`
- Create: `app/models.py`
- Create: `app/schemas.py`
- Create: `app/services/inference.py`
- Create: `app/services/repository.py`
- Test: `tests/test_api.py`

**Interfaces:**
- `POST /api/v1/detections` consumes a JPEG or PNG upload and returns job id, model name, latency, annotated image path, and boxes.
- `GET /api/v1/detections` returns paged persisted jobs.
- `GET /health` reports database and model readiness.

- [ ] Write API tests using a temporary SQLite database and a mocked model adapter.
- [ ] Implement validated uploads, model loading, annotated image output, database models, and deterministic response schemas.
- [ ] Run `pytest tests/test_api.py -v`.

### Task 5: Containerize and document the deliverable

**Files:**
- Create: `Dockerfile`
- Create: `compose.yaml`
- Create: `README.md`
- Create: `scripts/smoke_test.py`

- [ ] Build the API image with model and output directories mounted from the host.
- [ ] Add MySQL health checks and API dependency ordering to Compose.
- [ ] Start the stack, run the smoke test against a prepared test image, then query history.
- [ ] Document exact data preparation, training, metric location, API examples, limitations, and screenshots/artifacts to show during interviews.

