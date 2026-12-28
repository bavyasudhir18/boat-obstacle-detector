"""HTTP API: POST /detect, POST /detect/video, GET /health."""
import base64
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from service.detector import Detector, draw

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.onnx"))
CLASS_ID = int(os.getenv("CLASS_ID", "8"))  # 8 = 'boat' in COCO; 0 for our model
MODEL_NAME = os.getenv("MODEL_NAME", "yolo11n-coco-placeholder")
MODEL_VERSION = os.getenv("MODEL_VERSION", "0.1")
MAX_UPLOAD_MB = 50
MAX_PIXELS = 25_000_000
MAX_SECONDS = 20

app = FastAPI(title="Obstacle detector")
detector = Detector(MODEL_PATH, CLASS_ID) if MODEL_PATH.is_file() else None

Confidence = Query(0.25, ge=0.01, le=1.0, description="minimum score")


@app.exception_handler(RequestValidationError)
def bad_request(request, error):
    return JSONResponse(status_code=422, content={"detail": (
        "Send the file in a form field named 'file'. "
        "'conf' must be a number from 0.01 to 1.")})


def require_model():
    if detector is None:
        raise HTTPException(503, f"Model file not found: {MODEL_PATH}")
    return detector


def read_upload(upload):
    data = upload.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_MB} MB.")
    return data


@app.get("/health")
def health():
    body = {"model": MODEL_NAME, "version": MODEL_VERSION,
            "ready": detector is not None}
    return JSONResponse(body, status_code=200 if detector else 503)


@app.post("/detect")
def detect(file: UploadFile = File(...), conf: float = Confidence):
    model = require_model()
    data = np.frombuffer(read_upload(file), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Not a readable image. Use a JPEG or PNG file.")
    height, width = image.shape[:2]
    if height * width > MAX_PIXELS:
        raise HTTPException(413, "The image has more than 25 megapixels.")
    boxes = model.detect(image, conf)
    ok, jpeg = cv2.imencode(".jpg", draw(image, boxes))
    if not ok:
        raise HTTPException(500, "Could not encode the annotated image.")
    return {"width": width, "height": height, "boxes": boxes,
            "annotated_image": base64.b64encode(jpeg.tobytes()).decode()}


@app.post("/detect/video")
def detect_video(file: UploadFile = File(...), conf: float = Confidence):
    model = require_model()
    data = read_upload(file)
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / ("input" + Path(file.filename or "").suffix.lower())
        source.write_bytes(data)
        return process_video(model, source, Path(folder) / "out.webm", conf)


def process_video(model, source, target, conf):
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not 1 <= fps <= 120:
            fps = 25.0  # missing or nonsense frame rate in the file
        limit = int(MAX_SECONDS * fps) + 1
        too_long = f"The clip is longer than {MAX_SECONDS} seconds."
        # Refuse early if the header says so, and again while reading in case it lies.
        if capture.get(cv2.CAP_PROP_FRAME_COUNT) > limit:
            raise HTTPException(400, too_long)
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if len(frames) >= limit:
                raise HTTPException(400, too_long)
            boxes = model.detect(frame, conf)
            if writer is None:
                height, width = frame.shape[:2]
                if height * width > MAX_PIXELS:
                    raise HTTPException(413, "The video frames are too large.")
                writer = cv2.VideoWriter(str(target),
                                         cv2.VideoWriter_fourcc(*"VP80"),
                                         fps, (width, height))
                if not writer.isOpened():
                    raise HTTPException(500, "Could not create the annotated clip.")
            writer.write(draw(frame, boxes))
            frames.append({"frame": len(frames), "boxes": boxes})
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if not frames:
        raise HTTPException(400, "Not a readable video. Use an MP4, AVI or WebM file.")
    return {"fps": fps, "frames": frames, "video_mime": "video/webm",
            "annotated_video": base64.b64encode(target.read_bytes()).decode()}
