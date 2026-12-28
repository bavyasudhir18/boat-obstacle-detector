import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from service.app import app

client = TestClient(app)


def jpeg(width=640, height=480):
    return cv2.imencode(".jpg", np.zeros((height, width, 3), np.uint8))[1].tobytes()


def clip(path, seconds, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 240))
    for _ in range(int(seconds * fps)):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()
    return path.read_bytes()


def send(url, data, name="x.jpg"):
    return client.post(url, files={"file": (name, data)})


def test_health_reports_ready():
    body = client.get("/health").json()
    assert body["ready"] is True and body["model"] and body["version"]


def test_image_returns_boxes_and_annotated_copy():
    response = send("/detect", jpeg())
    assert response.status_code == 200
    body = response.json()
    assert body["boxes"] == [] and body["annotated_image"]


@pytest.mark.parametrize("data", [b"", b"this is not an image"])
def test_bad_image_gets_a_clear_message(data):
    response = send("/detect", data)
    assert response.status_code == 400
    assert response.json()["detail"]


def test_missing_file_gets_a_clear_message():
    response = client.post("/detect")
    assert response.status_code == 422
    assert "file" in response.json()["detail"]


def test_short_clip_returns_boxes_per_frame(tmp_path):
    response = send("/detect/video", clip(tmp_path / "a.avi", 1), "a.avi")
    assert response.status_code == 200
    body = response.json()
    assert len(body["frames"]) == 10 and body["annotated_video"]


def test_clip_over_20_seconds_is_refused(tmp_path):
    response = send("/detect/video", clip(tmp_path / "b.avi", 25), "b.avi")
    assert response.status_code == 400
    assert "20 seconds" in response.json()["detail"]


def test_text_file_is_not_a_video():
    assert send("/detect/video", b"hello", "a.mp4").status_code == 400
