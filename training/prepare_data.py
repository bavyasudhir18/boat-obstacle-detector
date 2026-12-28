"""Turn MODD2 into a YOLO dataset and build splits A and B.

Usage:  python -m training.prepare_data

Reads   data/modd2/MODD2_annotations_v2_rectified.zip
        data/modd2/MODD2_video_data_rectified.zip
Writes  data/prepared/images, labels and one image list per split and part
        splits/   which sequences (B) or frames (A) are in train, val and test
        data/rskd_data.zip   the images, labels and lists, to upload for Colab
"""
import io
import json
import random
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
import scipy.io

SOURCE = Path("data/modd2")
OUT = Path("data/prepared")
SPLITS = Path("splits")
EVERY = 5   # neighbouring frames are nearly identical, so keep every 5th
SEED = 0

# Split B holds out whole recordings (the "kopeNN" prefix), not just sequences:
# some sequences are consecutive pieces of one recording, e.g. 61851-62671 and
# 62671-63461, so splitting between them would still leak.
TEST_RECORDINGS = {"kope75", "kope82"}
VAL_RECORDINGS = {"kope71"}


def to_yolo(boxes, width, height):
    """MODD2 boxes are [x, y, w, h] in pixels; YOLO wants centre and size, 0-1."""
    lines = []
    for x, y, w, h in boxes:
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + w, width), min(y + h, height)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lines.append(f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                     f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return lines


def read_annotations(archive):
    """{(sequence, frame): array of boxes} for every annotated left-camera frame."""
    found = {}
    for name in archive.namelist():
        match = re.search(r"([^/]+)/ground_truth/(\d+)L\.mat$", name)
        if match:
            data = scipy.io.loadmat(io.BytesIO(archive.read(name)))
            boxes = data["annotations"][0, 0]["obstacles"]
            found[match.groups()] = boxes.reshape(-1, 4) if boxes.size else np.empty((0, 4))
    return found


def write_list(name, items):
    (OUT / f"{name}.txt").write_text(
        "".join(f"./images/{i}.jpg\n" for i in items))   # relative: works on Colab too


def main():
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(exist_ok=True)

    with zipfile.ZipFile(SOURCE / "MODD2_annotations_v2_rectified.zip") as archive:
        annotations = read_annotations(archive)

    kept, no_image = {}, 0   # kept: {item id: sequence}
    with zipfile.ZipFile(SOURCE / "MODD2_video_data_rectified.zip") as video:
        images = set(video.namelist())
        for sequence in sorted({s for s, _ in annotations}):
            frames = sorted(f for s, f in annotations if s == sequence)
            for frame in frames[::EVERY]:
                member = f"video_data/{sequence}/framesRectified/{frame}L.jpg"
                if member not in images:
                    no_image += 1
                    continue
                raw = video.read(member)
                height, width = cv2.imdecode(np.frombuffer(raw, np.uint8), 1).shape[:2]
                item = f"{sequence}_{frame}"
                (OUT / "images" / f"{item}.jpg").write_bytes(raw)
                lines = to_yolo(annotations[sequence, frame], width, height)
                (OUT / "labels" / f"{item}.txt").write_text("".join(l + "\n" for l in lines))
                kept[item] = sequence

    recording = {item: seq.split("-")[0] for item, seq in kept.items()}
    split_b = {
        "test": [i for i in kept if recording[i] in TEST_RECORDINGS],
        "val": [i for i in kept if recording[i] in VAL_RECORDINGS],
    }
    split_b["train"] = [i for i in kept
                        if recording[i] not in TEST_RECORDINGS | VAL_RECORDINGS]

    # Split A: the same frames and the same part sizes, but assigned at random.
    shuffled = list(kept)
    random.Random(SEED).shuffle(shuffled)
    n_test, n_val = len(split_b["test"]), len(split_b["val"])
    split_a = {"test": shuffled[:n_test],
               "val": shuffled[n_test:n_test + n_val],
               "train": shuffled[n_test + n_val:]}

    for part in ("train", "val", "test"):
        write_list(f"split_a_{part}", sorted(split_a[part]))
        write_list(f"split_b_{part}", sorted(split_b[part]))
    (SPLITS / "split_b_sequences.json").write_text(json.dumps(
        {p: sorted({kept[i] for i in items}) for p, items in split_b.items()}, indent=2))
    (SPLITS / "split_a_frames.json").write_text(json.dumps(
        {p: sorted(items) for p, items in split_a.items()}, indent=1))

    with zipfile.ZipFile(OUT.parent / "rskd_data.zip", "w") as bundle:
        for path in sorted([*(OUT / "images").glob("*.jpg"),
                            *(OUT / "labels").glob("*.txt"), *OUT.glob("*.txt")]):
            bundle.write(path, path.relative_to(OUT).as_posix())

    print(f"kept {len(kept)} frames, {no_image} annotated frames had no image")
    for name, split in (("A", split_a), ("B", split_b)):
        for part in ("train", "val", "test"):
            boxes = sum(len((OUT / "labels" / f"{i}.txt").read_text().splitlines())
                        for i in split[part])
            print(f"split {name} {part}: {len(split[part])} frames, {boxes} boxes")


if __name__ == "__main__":
    main()
