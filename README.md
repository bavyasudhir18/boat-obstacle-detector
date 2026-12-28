# Obstacle detector for an unmanned boat (CV-1)

Finds obstacles in images and short clips from a boat. All obstacles are one class.

## Run

```
docker compose up
```

Then open http://localhost:8080. API:

```
curl -F "file=@photo.jpg" "http://localhost:8080/detect?conf=0.25"
curl -F "file=@clip.mp4" http://localhost:8080/detect/video
curl http://localhost:8080/health
```

## Data

The brief's dataset (MODD) could not be downloaded: its server, vision.fe.uni-lj.si,
timed out from 23 December. I used **MODD2**, the newer dataset from the same lab
(data.vicos.si), taking every 5th left-camera frame: 2,335 frames.

- **Split B** (honest): whole recordings are held out. Some sequences are consecutive
  pieces of one recording, so splitting by sequence alone would still leak.
  See `splits/split_b_sequences.json`.
- **Split A**: the same frames and part sizes, assigned at random
  (`splits/split_a_frames.json`).

Something odd: some moored yachts and docks have no label, so finding them counts
as a false alarm.

## Results

CPU: AMD Ryzen 5 5600H. Split B is the number to trust.

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---|---|
| COCO baseline, no training | B | 0.294 | 65 |
| Your model | A (random frames) | 0.801 | 64 |
| Your model | B (whole sequences) | 0.554 | 63 |
| Your model, ONNX | B (whole sequences) | 0.547 | 59 |

TODO: why A and B differ, in your own words. Note that the test parts also differ
in box count (A: 1,172, B: 501).

## One decision and what it cost

TODO (for example: 640 px input keeps the CPU time low, but tiny distant obstacles
become only a few pixels wide).

## What still fails

Distant boats a few pixels wide are missed, as are boats cut off at the frame edge or
pale against a wall. Dark shoreline shapes and close-up quay walls cause false alarms.
Five examples with likely causes: [failures/](failures/README.md).

## Reproduce

```
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m training.prepare_data     # needs the two MODD2 zips in data/modd2/
# train: training/train_colab.ipynb on Colab
python -m evaluation.evaluate runs/split_b_best.pt data/prepared/split_b_test.txt
python -m pytest
```

## AI use and others' code

AI (Claude) wrote the first versions of the code and this README. TODO: say how you
checked it. Uses Ultralytics YOLO11 (AGPL-3.0), ONNX Runtime, FastAPI and nginx.
