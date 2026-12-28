"""Draw the sample inputs. They are self-made, so they can be shared freely.

Usage:  python samples/make_samples.py
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
W, H, HORIZON = 640, 480, 200


def scene(step=0):
    """A drawn sea with a buoy coming closer and a distant boat."""
    rng = np.random.default_rng(0)
    image = np.zeros((H, W, 3), np.float32)
    image[:HORIZON] = np.linspace((235, 215, 190), (225, 222, 215), HORIZON)[:, None]
    image[HORIZON:] = np.linspace((165, 160, 140), (105, 100, 75), H - HORIZON)[:, None]
    image[HORIZON:] += rng.normal(0, 5, (H - HORIZON, W, 1))
    image = np.clip(image, 0, 255).astype(np.uint8)

    size = 14 + step
    x, y = 210, 270 + step
    cv2.ellipse(image, (x, y), (size, int(size * 1.5)), 0, 0, 360, (35, 35, 40), -1)
    bx = 430 - step
    hull = np.array([[bx, 196], [bx + 60, 196], [bx + 50, 210], [bx + 8, 210]])
    cv2.fillPoly(image, [hull], (60, 50, 45))
    cv2.rectangle(image, (bx + 20, 184), (bx + 40, 196), (240, 240, 240), -1)
    return cv2.GaussianBlur(image, (3, 3), 0)


def main():
    cv2.imwrite(str(HERE / "sea.jpg"), scene(12))
    writer = cv2.VideoWriter(str(HERE / "sea.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             10, (W, H))
    for step in range(30):  # 3 seconds
        writer.write(scene(step))
    writer.release()
    (HERE / "broken.jpg").write_text("This is not an image. The app should say so.\n")


if __name__ == "__main__":
    main()
