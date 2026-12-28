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

Sample inputs (drawn by `samples/make_samples.py`, so free to share): `samples/sea.jpg`,
`samples/sea.mp4` and `samples/broken.jpg`, which shows the error message.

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

**What the baseline never finds.** Even at the lowest confidence, the COCO boat class
misses 132 of 201 obstacles under 16 px (at 640 px input) and 49 of 300 larger ones.
In a sample of its misses: mooring posts, floats, navigation buoys and distant vessels.

**Why A scores higher (0.801) than B (0.554).** In split A, 88% of test frames have a
training frame at most 5 video frames away, and 99% within 10. The model is largely
tested on scenes it has already seen. In split B the two test recordings (kope75,
kope82) are never used in training or validation, so the objects, background and
light in them are new to the model. The test sets also differ (A has 1,172 boxes, B
has 501), so not all of the gap is necessarily leakage.

**The number I would give a customer is 0.554** (0.547 as served, ONNX), because it is
measured on recordings the model has not seen. It comes from only two recordings, so
performance in a new harbour could be higher or lower.

## One decision and what it cost

**The model takes a 640 px input** to stay fast on a CPU (59 ms per frame). Frames are
1278 px wide, so every obstacle is shrunk to about half size. In split B, 201 of 501
labelled obstacles are then under 16 px across. At confidence 0.25 the model finds
38% of those, against 54% of larger ones. I did not train at a larger size, so I do
not know how much of this a larger input would recover.

## What still fails

Distant boats a few pixels wide are missed, as are boats cut off at the frame edge or
pale against a wall. Dark shoreline shapes and close-up quay walls cause false alarms.
The detector does not warn about the shore or quays; water-edge segmentation (MODD2 has
sea-edge labels) would be needed for that.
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

AI (Claude) wrote the first versions of the code and this README. Checks run:

- 20 random frames drawn with their boxes and inspected.
- Unit tests for the scoring function and the API (`python -m pytest`).
- The exported model: mAP50 0.547 against 0.554 before export.
- The API and the evaluation code returned identical boxes on 100 of 100 test frames.

TODO: what you checked yourself.

Data: MODD2, Bovcon et al., "Stereo obstacle detection for unmanned surface vehicles by
IMU-assisted semantic segmentation", Robotics and Autonomous Systems 104, 2018.
Uses Ultralytics YOLO11 (AGPL-3.0), ONNX Runtime, FastAPI and nginx.
