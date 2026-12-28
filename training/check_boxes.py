"""Draw 20 random frames with their boxes into one sheet, to check labels by eye.

Usage:  python -m training.check_boxes
"""
import random
from pathlib import Path

import cv2
import numpy as np

OUT = Path("data/prepared")


def main():
    images = sorted((OUT / "images").glob("*.jpg"))
    tiles = []
    for path in random.Random(1).sample(images, 20):
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        for line in (OUT / "labels" / f"{path.stem}.txt").read_text().splitlines():
            _, cx, cy, w, h = map(float, line.split())
            cv2.rectangle(image, (int((cx - w / 2) * width), int((cy - h / 2) * height)),
                          (int((cx + w / 2) * width), int((cy + h / 2) * height)),
                          (0, 0, 255), 3)
        tile = cv2.resize(image, (480, 360))
        cv2.putText(tile, path.stem[:6] + " " + path.stem[-8:], (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(tile)
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 20, 4)])
    cv2.imwrite(str(OUT / "check_20_frames.jpg"), sheet)
    print("wrote", OUT / "check_20_frames.jpg")


if __name__ == "__main__":
    main()
