"""Score a trained model (.pt) or an exported one (.onnx) on a test list, on the CPU.

Usage:  python -m evaluation.evaluate runs/split_b_best.pt data/prepared/split_b_test.txt
        python -m evaluation.evaluate models/model.onnx data/prepared/split_b_test.txt

The .onnx file is run with the same Detector class the API uses.
"""
import argparse
import time
from pathlib import Path

import cv2

from evaluation.baseline import load_truth
from evaluation.metrics import average_precision

LOW_CONF = 0.001  # AP needs the whole range of scores


def make_predictor(weights, class_id):
    """Return a function: image -> [(x1, y1, x2, y2, score), ...]."""
    if weights.suffix == ".onnx":
        from service.detector import Detector
        detector = Detector(weights, class_id)
        return lambda image: [
            (b["x1"], b["y1"], b["x2"], b["y2"], b["score"])
            for b in detector.detect(image, LOW_CONF)
        ]

    from ultralytics import YOLO
    model = YOLO(str(weights))

    def predict(image):
        result = model.predict(image, conf=LOW_CONF, classes=[class_id],
                               imgsz=640, device="cpu", verbose=False)[0]
        return [(*box, score) for box, score in
                zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("image_list", type=Path)
    parser.add_argument("--class-id", type=int, default=0)
    args = parser.parse_args()

    paths = [args.image_list.parent / p
             for p in args.image_list.read_text().splitlines() if p.strip()]
    predict = make_predictor(args.weights, args.class_id)
    predict(cv2.imread(str(paths[0])))  # warm-up, not timed

    predictions, truth, seconds = {}, {}, 0.0
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"cannot read image: {path}")
        start = time.perf_counter()
        boxes = predict(image)
        seconds += time.perf_counter() - start
        height, width = image.shape[:2]
        predictions[str(path)] = boxes
        truth[str(path)] = load_truth(path, width, height)

    print(f"model: {args.weights}   images: {len(paths)}")
    print(f"mAP50: {average_precision(predictions, truth):.3f}")
    print(f"ms per frame (CPU): {1000 * seconds / len(paths):.1f}")


if __name__ == "__main__":
    main()
