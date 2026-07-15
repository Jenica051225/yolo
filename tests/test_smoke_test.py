from __future__ import annotations

import importlib.util
from http.client import RemoteDisconnected
from pathlib import Path

import pytest


def _load_module():
    path = Path("scripts/smoke_test.py")
    spec = importlib.util.spec_from_file_location("smoke_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validate_detection_response_requires_completed_box_and_annotation() -> None:
    smoke_test = _load_module()

    smoke_test.validate_detection_response(
        {
            "status": "completed",
            "boxes": [{"class_name": "crazing"}],
            "annotated_image_url": "/outputs/annotated/example.png",
        }
    )

    with pytest.raises(RuntimeError, match="at least one detection box"):
        smoke_test.validate_detection_response(
            {"status": "completed", "boxes": [], "annotated_image_url": "/outputs/a.png"}
        )


def test_multipart_request_uses_real_crlf_boundaries() -> None:
    smoke_test = _load_module()

    request = smoke_test.multipart_request(
        "http://example.test/api/v1/detections",
        Path("data/neu_det/images/test/crazing_101.jpg"),
    )

    assert b"\r\n" in request.data
    assert b"\\r\\n" not in request.data


def test_request_json_wraps_transient_connection_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    smoke_test = _load_module()

    def close_connection(*_args, **_kwargs):
        raise RemoteDisconnected("Remote end closed connection without response")

    monkeypatch.setattr(smoke_test, "urlopen", close_connection)

    with pytest.raises(RuntimeError, match="Could not reach"):
        smoke_test.request_json(smoke_test.Request("http://example.test/health"), 1)
