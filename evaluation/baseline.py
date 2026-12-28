"""COCO-pretrained detector, 'boat' class only, no training.

Usage:  python -m evaluation.baseline path/to/split_b_test.txt

The list file has one image path per line. Each image .../images/name.jpg needs a
label file .../labels/name.txt in YOLO format: "class cx cy width height", all as
fractions of the image size. An empty label file means no obstacles.
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from evaluation.metrics import average_precision

COCO_BOAT = 8  # index of 'boat' in the 80 COCO classes


def load_truth(image_path, width, height):
    label = image_path.parent.parent / "labels" / (image_path.stem + ".txt")
    boxes = []
    for line in label.read_text().splitlines():
        _, cx, cy, w, h = map(float, line.split())
        boxes.append(((cx - w / 2) * width, (cy - h / 2) * height,
                      (cx + w / 2) * width, (cy + h / 2) * height))
    return boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_list", type=Path)
    parser.add_argument("--weights", default="yolo11n.pt")
    args = parser.parse_args()

    paths = [args.image_list.parent / p
             for p in args.image_list.read_text().splitlines() if p.strip()]
    model = YOLO(args.weights)
    # conf is very low on purpose: AP needs the whole range of scores.
    settings = dict(classes=[COCO_BOAT], conf=0.001, device="cpu", verbose=False)

    predictions, truth, seconds = {}, {}, 0.0
    model.predict(cv2.imread(str(paths[0])), **settings)  # warm-up, not timed
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"cannot read image: {path}")
        start = time.perf_counter()
        result = model.predict(image, **settings)[0]
        seconds += time.perf_counter() - start

        height, width = image.shape[:2]
        key = str(path)
        truth[key] = load_truth(path, width, height)
        predictions[key] = [
            (*box, score) for box, score in
            zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())
        ]

    print(f"images: {len(paths)}")
    print(f"mAP50: {average_precision(predictions, truth):.3f}")
    print(f"ms per frame (CPU): {1000 * seconds / len(paths):.1f}")


if __name__ == "__main__":
    main()
