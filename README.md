# Obstacle detector for an unmanned boat (CV-1)

Finds obstacles (one class) in images and clips of up to 20 seconds. On recordings it
never saw, it scores **mAP50 0.554** (0.547 as served).

## Run

Needs Git and Docker Desktop (running). No GPU needed.

```
git clone https://github.com/bavyasudhir18/boat-obstacle-detector.git
cd boat-obstacle-detector
docker compose up
```

The first build downloads images and packages. Then open http://localhost:8080, choose
a file from `samples/` and move the confidence slider. Stop with `Ctrl+C`, then
`docker compose down`.

Example API calls (in Windows PowerShell type `curl.exe`):

```
curl -F "file=@samples/sea.jpg" "http://localhost:8080/detect?conf=0.25"
curl -F "file=@samples/sea.mp4" http://localhost:8080/detect/video
curl http://localhost:8080/health
```

`/detect` returns `{"boxes": [{"x1", "y1", "x2", "y2", "score"}], ...}` and an annotated
JPEG (base64). `samples/broken.jpg` shows the bad-input message. The samples are drawn
by `samples/make_samples.py`, so they are free to share.

**How a request flows:** web page → gateway (nginx, the one address) → model service
(FastAPI running the ONNX model) → boxes back to the page.

## Results

CPU: AMD Ryzen 5 5600H. **Split B is the number to trust.**

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---|---|
| COCO baseline, no training | B | 0.294 | 65 |
| My model | A (random frames) | 0.801 | 64 |
| My model | B (whole sequences) | 0.554 | 63 |
| My model, ONNX | B (whole sequences) | 0.547 | 59 |

**Why A is higher than B.** In A, 88% of test frames have a training frame at most 5
video frames away, so the model is tested on scenes it has nearly seen. B's test
recordings are never used in training or validation. The test sets also differ (1,172
and 501 boxes), so not all of the gap is necessarily leakage. I would give a customer
the B number; it rests on only two recordings, so a new harbour could differ.

**Baseline misses.** Even at the lowest confidence, the COCO `boat` class misses 132 of
201 obstacles under 16 px (at 640 px input) and 49 of 300 larger ones, among them
mooring posts, floats, navigation buoys and distant vessels.

## Process

1. **Data.** The brief's dataset (MODD) server timed out from 23 December, so I used
   **MODD2** from the same lab (data.vicos.si): every 5th left-camera frame, 2,335
   frames. Odd: some moored yachts and docks have no label.
2. **Splits.** B holds out whole recordings, because some sequences are consecutive
   pieces of one recording: train `kope67`, `kope81`; validation `kope71`; test
   `kope75`, `kope82`. A uses the same part sizes at random.
3. **Training.** YOLO11n from COCO weights on a Colab T4: 640 px, 50 epochs, patience 15,
   batch 16, seed 0, same settings for both splits. Best epoch chosen on validation.
4. **Export.** The split B model to ONNX, served with ONNX Runtime.

**One decision and its cost.** A 640 px input keeps CPU time low (59 ms), but frames are
1278 px wide, so obstacles shrink by half. In split B, the model finds 38% of the 201
obstacles under 16 px (confidence 0.25) against 54% of larger ones. I did not train at
a larger size, so I do not know how much that would recover.

**What still fails.** Small distant boats, boats cut off at the frame edge or pale
against a wall, and false alarms on dark shorelines and close quay walls. It does not
warn about the shore itself. Five examples: [failures/](failures/README.md).

## Files

```
docker-compose.yml   starts the three containers
gateway/             nginx: one address for the page and the API
web/                 web page and slider
service/             API (app.py) and ONNX inference (detector.py)
models/              served ONNX model; trained split A and B weights
training/            data preparation, label check, Colab notebook with its output
splits/              which sequences (B) and frames (A) are in train, val and test
evaluation/          mAP50, baseline, scoring and failure finder
tests/               tests of the scoring function and the API
samples/             sample inputs
failures/            five split B failures with captions
```

## Reproduce the numbers

Python 3.9. Put `MODD2_video_data_rectified.zip` and
`MODD2_annotations_v2_rectified.zip` (from data.vicos.si) in `data/modd2/`.

```
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m training.prepare_data      # dataset, splits and data/rskd_data.zip
python -m training.check_boxes       # 20 random frames with boxes
python -m evaluation.baseline data/prepared/split_b_test.txt
python -m evaluation.evaluate models/split_a_best.pt data/prepared/split_a_test.txt
python -m evaluation.evaluate models/split_b_best.pt data/prepared/split_b_test.txt
python -m evaluation.evaluate models/model.onnx data/prepared/split_b_test.txt
python -m pytest
```

To train again, upload `data/rskd_data.zip` to Google Drive and run
`training/train_colab.ipynb`.

## AI use, checks and others' code

AI (Claude) wrote the first versions of the code and documents. I reviewed these checks:

- Good and bad inputs in the web page, and the confidence slider.
- 20 random frames with their boxes.
- The five failure images and their likely causes.
- Unit tests for the scoring function and the API.
- Score compared before and after export; the API and the evaluation code returned
  identical boxes on 100 of 100 test frames.

Data: MODD2, Bovcon et al., "Stereo obstacle detection for unmanned surface vehicles by
IMU-assisted semantic segmentation", Robotics and Autonomous Systems 104, 2018.
Libraries: Ultralytics YOLO11 (AGPL-3.0), ONNX Runtime, FastAPI, OpenCV, nginx.
