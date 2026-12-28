"""AP at IoU 0.5 for a single class ("obstacle").

Every row of the results table is scored with this one function, so the numbers
are comparable. Boxes are (x1, y1, x2, y2) in pixels.
"""
import numpy as np


def iou(box, boxes):
    """Overlap (intersection over union) between one box and an (N, 4) array."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def average_precision(predictions, ground_truth, iou_threshold=0.5):
    """Area under the precision-recall curve.

    predictions:  {image_id: [(x1, y1, x2, y2, score), ...]}
    ground_truth: {image_id: [(x1, y1, x2, y2), ...]}  (empty list = empty frame)

    A detection is correct if it overlaps a not-yet-matched true box by at least
    iou_threshold. Extra detections of the same object count as false alarms.
    """
    total = sum(len(boxes) for boxes in ground_truth.values())
    if total == 0:
        raise ValueError("ground truth has no boxes, so AP is undefined")

    # Most confident detections first, across all images.
    detections = sorted(
        ((p[4], image_id, p[:4]) for image_id, ps in predictions.items() for p in ps),
        key=lambda d: -d[0],
    )
    matched = {k: np.zeros(len(v), dtype=bool) for k, v in ground_truth.items()}
    correct = np.zeros(len(detections))

    for i, (_, image_id, box) in enumerate(detections):
        truths = np.asarray(ground_truth.get(image_id, []), dtype=float).reshape(-1, 4)
        if len(truths) == 0:
            continue  # detection on an empty frame: false alarm
        overlaps = iou(box, truths)
        overlaps[matched[image_id]] = -1
        best = int(np.argmax(overlaps))
        if overlaps[best] >= iou_threshold:
            matched[image_id][best] = True
            correct[i] = 1

    hits = np.cumsum(correct)
    recall = np.concatenate(([0.0], hits / total))
    precision = np.concatenate(([1.0], hits / np.arange(1, len(detections) + 1)))
    # At each recall, use the best precision reachable at that recall or higher.
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall) * precision[1:]))
