# Task 5 Report: Containerize, smoke-test, and document

## Deliverables

- `Dockerfile` installs pinned CPU PyTorch dependencies, runs as the `app` user, and starts `uvicorn app.main:app --host 0.0.0.0 --port 8000`.
- `compose.yaml` uses MySQL 8.4 with a named `mysql_data` volume and healthcheck. The API waits for health, mounts `./artifacts` read-only, writes `./outputs`, serves only `./outputs/annotated` at `/outputs/annotated/...`, and points at `/app/artifacts/train/weights/best.pt`.
- `scripts/smoke_test.py` waits for health, uploads a JPEG/PNG, requires completed status, a nonempty box list and annotation URL, fetches the annotation, and verifies history.
- `README.md` and `docs/interview-demo.md` document the evidence, safe metric wording, deployment procedure, and Chinese three-minute demonstration.

## Commands and results

```powershell
docker compose build api
$env:API_PORT='8002'; docker compose up -d; Remove-Item Env:API_PORT
.\.venv312\Scripts\python.exe scripts\smoke_test.py --base-url http://localhost:8002 --image data\neu_det\images\test\crazing_101.jpg
docker compose logs --no-color api
docker compose ps
docker compose down
docker volume inspect new-chat_mysql_data --format "{{.Name}}"
```

Port 8000 was already owned by an unrelated local Docker service. Compose still defaults to `8000:8000`; the supported `API_PORT=8002` override was used only for this local verification.

Actual successful smoke output:

```text
SMOKE TEST PASSED
health: {"database": true, "model": true}
detection: id=4, status=completed, detection_count=3
model_path: /app/artifacts/train/weights/best.pt
annotated_image_url: /outputs/annotated/6a207c427228470eac08346743f2cdca.png
history_total: 4
```

The real checkpoint loaded from the read-only host mount and returned three `crazing` boxes for `data/neu_det/images/test/crazing_101.jpg`; the annotated image endpoint returned HTTP 200.

## Container and log checks

Before shutdown, `docker compose ps` reported:

```text
new-chat-api-1    Up     0.0.0.0:8002->8000/tcp
new-chat-mysql-1  Up (healthy)  3306/tcp, 33060/tcp
```

The final API log contained clean startup plus successful GET/POST/annotation/history HTTP 200/201 requests, with no errors. `docker compose down` removed containers and the network without `-v`; `new-chat_mysql_data` remains present.

## Additional verification

```powershell
.\.venv312\Scripts\python.exe -m pytest tests\test_smoke_test.py tests\test_api.py -q
```

Result: `14 passed in 1.49s`.

## Fresh-clone model preflight

`README.md` now states that the repository does not contain or version-control trained weights. Before Compose can serve inference, a new environment must either run `scripts/prepare_dataset.py` followed by `scripts/train.py`, or obtain a trusted artifact package, place `best.pt` at `artifacts/train/weights/best.pt`, and compare its SHA-256 with the package publisher's value. It also documents `curl.exe -i http://localhost:8000/health`: `200` with `"model":true` is required for inference; `503` with `"model":false` is the expected state when the checkpoint is absent.

## Commit

Commit hash: `a16df9e1da00c46c0d4e660ecd9c8b38536470f9` (amended below to include this report update)
