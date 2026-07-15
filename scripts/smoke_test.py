"""Exercise a running detection API with a real image upload."""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="API base URL, for example http://localhost:8000")
    parser.add_argument("--image", required=True, type=Path, help="JPEG or PNG image to upload")
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    return parser.parse_args()


def request_json(request: Request, timeout_seconds: float) -> tuple[int, dict[str, Any]]:
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read().decode("utf-8")
            return response.status, json.loads(raw)
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {request.full_url}: {body}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach {request.full_url}: {exc.reason}") from exc
    except OSError as exc:
        raise RuntimeError(f"Could not reach {request.full_url}: {exc}") from exc


def wait_for_health(base_url: str, timeout_seconds: float) -> dict[str, Any]:
    health_url = urljoin(base_url.rstrip("/") + "/", "health")
    deadline = time.monotonic() + timeout_seconds
    last_error = "service did not respond"
    while time.monotonic() < deadline:
        try:
            status, body = request_json(Request(health_url), timeout_seconds=5)
            if status == 200 and body.get("database") is True and body.get("model") is True:
                return body
            last_error = f"health returned {status}: {body}"
        except RuntimeError as exc:
            last_error = str(exc)
        time.sleep(2)
    raise RuntimeError(f"Timed out waiting for healthy API at {health_url}: {last_error}")


def multipart_request(url: str, image_path: Path) -> Request:
    content_type, _ = mimetypes.guess_type(image_path.name)
    if content_type not in {"image/jpeg", "image/png"}:
        raise ValueError(f"Smoke image must be JPEG or PNG, got {image_path.name}")
    boundary = uuid.uuid4().hex
    payload = image_path.read_bytes()
    body = b"".join(
        [
            f"--{boundary}\r\n".encode(),
            (
                "Content-Disposition: form-data; name=\"file\"; "
                f"filename=\"{image_path.name}\"\r\n"
            ).encode(),
            f"Content-Type: {content_type}\r\n\r\n".encode(),
            payload,
            f"\r\n--{boundary}--\r\n".encode(),
        ]
    )
    return Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )


def validate_detection_response(response: dict[str, Any]) -> None:
    if response.get("status") != "completed":
        raise RuntimeError(f"Detection did not complete: {response}")
    if not isinstance(response.get("boxes"), list) or not response["boxes"]:
        raise RuntimeError(f"Expected at least one detection box, got: {response}")
    if not isinstance(response.get("annotated_image_url"), str) or not response["annotated_image_url"]:
        raise RuntimeError(f"Expected an annotated image URL, got: {response}")


def run_smoke(base_url: str, image_path: Path, timeout_seconds: float) -> dict[str, Any]:
    if not image_path.is_file():
        raise FileNotFoundError(f"Smoke image is missing: {image_path}")
    normalized_base_url = base_url.rstrip("/") + "/"
    health = wait_for_health(normalized_base_url, timeout_seconds)
    detection_url = urljoin(normalized_base_url, "api/v1/detections")
    status, detection = request_json(multipart_request(detection_url, image_path), timeout_seconds)
    if status != 201:
        raise RuntimeError(f"Expected 201 from detection endpoint, got {status}: {detection}")
    validate_detection_response(detection)

    annotated_url = urljoin(normalized_base_url, detection["annotated_image_url"].lstrip("/"))
    try:
        with urlopen(Request(annotated_url), timeout=timeout_seconds) as response:
            if response.status != 200 or not response.read():
                raise RuntimeError(f"Annotated image fetch failed with status {response.status}")
    except HTTPError as exc:
        raise RuntimeError(f"Could not fetch annotated image {annotated_url}: HTTP {exc.code}") from exc

    history_status, history = request_json(Request(detection_url), timeout_seconds)
    if history_status != 200 or not isinstance(history.get("items"), list):
        raise RuntimeError(f"History endpoint failed: HTTP {history_status}, payload={history}")
    if not any(item.get("id") == detection.get("id") for item in history["items"]):
        raise RuntimeError(f"Created detection {detection.get('id')} was not present in history: {history}")
    return {"health": health, "detection": detection, "history_total": history.get("total")}


def main() -> None:
    args = parse_args()
    try:
        result = run_smoke(args.base_url, args.image, args.timeout_seconds)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"SMOKE TEST FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(result, indent=2, sort_keys=True))
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
