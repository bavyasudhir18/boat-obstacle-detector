"""Run a YOLO11 ONNX model with ONNX Runtime (no PyTorch needed).

The API and the evaluation of the exported model both use this class, so they
give the same boxes.
"""
import cv2
import numpy as np
import onnxruntime as ort

SIZE = 640        # the model was exported for 640 x 640 input
NMS_IOU = 0.7     # boxes overlapping more than this are one object
MAX_BOXES = 300


def letterbox(image):
    """Resize keeping the aspect ratio, then pad with grey to SIZE x SIZE."""
    height, width = image.shape[:2]
    scale = min(SIZE / height, SIZE / width)
    new_w, new_h = round(width * scale), round(height * scale)
    if (new_w, new_h) != (width, height):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (SIZE - new_w) / 2, (SIZE - new_h) / 2
    top, bottom = round(pad_y - 0.1), round(pad_y + 0.1)
    left, right = round(pad_x - 0.1), round(pad_x + 0.1)
    image = cv2.copyMakeBorder(image, top, bottom, left, right,
                               cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return image, scale, left, top


class Detector:
    def __init__(self, model_path, class_id=0):
        self.session = ort.InferenceSession(str(model_path),
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.class_id = class_id  # which model output counts as "obstacle"

    def detect(self, image, conf=0.25):
        """image: BGR array from OpenCV. Returns a list of box dicts."""
        padded, scale, left, top = letterbox(image)
        tensor = padded[:, :, ::-1].transpose(2, 0, 1)[None]  # BGR->RGB, NCHW
        tensor = np.ascontiguousarray(tensor, dtype=np.float32) / 255.0

        # Output is (1, 4 + classes, candidates): cx, cy, w, h, class scores.
        output = self.session.run(None, {self.input_name: tensor})[0][0]
        scores = output[4 + self.class_id]
        keep = scores > conf
        if not keep.any():
            return []
        cx, cy, w, h = output[:4, keep]
        scores = scores[keep]

        # Undo the padding and resizing to get original-image pixels.
        height, width = image.shape[:2]
        x1 = np.clip((cx - w / 2 - left) / scale, 0, width)
        y1 = np.clip((cy - h / 2 - top) / scale, 0, height)
        x2 = np.clip((cx + w / 2 - left) / scale, 0, width)
        y2 = np.clip((cy + h / 2 - top) / scale, 0, height)

        xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
        chosen = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), conf, NMS_IOU)
        return [
            {"x1": round(float(x1[i]), 1), "y1": round(float(y1[i]), 1),
             "x2": round(float(x2[i]), 1), "y2": round(float(y2[i]), 1),
             "score": round(float(scores[i]), 4)}
            for i in np.array(chosen).reshape(-1)[:MAX_BOXES]
        ]


def draw(image, boxes):
    """Return a copy of the image with the boxes drawn on it."""
    out = image.copy()
    for box in boxes:
        p1 = (int(box["x1"]), int(box["y1"]))
        p2 = (int(box["x2"]), int(box["y2"]))
        cv2.rectangle(out, p1, p2, (0, 140, 255), 2)
        cv2.putText(out, f"{box['score']:.2f}", (p1[0], max(p1[1] - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 1, cv2.LINE_AA)
    return out
