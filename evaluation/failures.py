"""Save the worst split B test frames, to pick five failures from.

Usage:  python -m evaluation.failures models/model.onnx data/prepared/split_b_test.txt

Green boxes are the labels, red boxes are detections (score 0.25 or higher).
At most two frames per sequence are kept, so they are not near-copies.
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from evaluation.baseline import load_truth
from evaluation.metrics import iou
from service.detector import Detector

OUT = Path("runs/failure_candidates")


def count_errors(truth, found):
    """(missed labels, false alarms) for one frame at 50% overlap."""
    unmatched = list(truth)
    false_alarms = 0
    for box in sorted(found, key=lambda b: -b["score"]):
        xyxy = (box["x1"], box["y1"], box["x2"], box["y2"])
        if unmatched:
            overlaps = iou(xyxy, np.asarray(unmatched, dtype=float))
            best = int(np.argmax(overlaps))
            if overlaps[best] >= 0.5:
                unmatched.pop(best)
                continue
        false_alarms += 1
    return len(unmatched), false_alarms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("image_list", type=Path)
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()

    detector = Detector(args.weights, args.class_id)
    results = []
    for line in args.image_list.read_text().splitlines():
        path = args.image_list.parent / line
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        truth = load_truth(path, width, height)
        found = detector.detect(image, 0.25)
        missed, false_alarms = count_errors(truth, found)
        if missed or false_alarms:
            results.append((missed, false_alarms, path, truth, found))

    OUT.mkdir(parents=True, exist_ok=True)
    per_sequence = Counter()
    saved = 0
    # Alternate between the frames with most misses and most false alarms.
    by_missed = sorted(results, key=lambda r: -r[0])
    by_false = sorted(results, key=lambda r: -r[1])
    chosen = set()
    for pair in zip(by_missed, by_false):
        for missed, false_alarms, path, truth, found in pair:
            sequence = path.stem.rsplit("_", 1)[0]
            if saved >= args.count or path in chosen or per_sequence[sequence] >= 2:
                continue
            image = cv2.imread(str(path))
            for x1, y1, x2, y2 in truth:
                cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            for b in found:
                cv2.rectangle(image, (int(b["x1"]), int(b["y1"])),
                              (int(b["x2"]), int(b["y2"])), (0, 0, 255), 2)
            cv2.imwrite(str(OUT / f"{path.stem}_missed{missed}_false{false_alarms}.jpg"), image)
            chosen.add(path)
            per_sequence[sequence] += 1
            saved += 1
    print(f"{len(results)} frames have at least one error; saved {saved} to {OUT}")


if __name__ == "__main__":
    main()
