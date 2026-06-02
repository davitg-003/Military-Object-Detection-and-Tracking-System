# YOLO + NanoTrack + SIFT ReID Multi Object Tracker

Object tracking system based on:

* YOLO (object detection)
* NanoTrack (single object tracking)
* Kalman Filter (motion prediction)
* SIFT ReID (identity recovery)
* OpenCV

The tracker supports:

* Multiple object tracking
* ID persistence
* Lost target recovery
* SIFT-based re-identification
* Kalman motion prediction
* Video processing
* Image testing

## Project Structure

```text
project/
│
├── models/
│   ├── best.pt
│   ├── nanotrack_backbone_sim.onnx
│   └── nanotrack_head_sim.onnx
│
├── videos/
│
├── outputs/
│
├── images/
│
├── image_results/
│
├── tracker/
│   ├── __init__.py
│   ├── config.py
│   ├── models.py
│   ├── helpers.py
│   ├── sift_reid.py
│   ├── kalman.py
│   ├── tracking.py
│   └── video_processor.py
│
├── scripts/
│   ├── track_videos.py
│   └── test_images.py
│
├── requirements.txt
└── README.md
```

## Models

Place the models inside the `models` directory:

```text
models/
├── best.pt
├── nanotrack_backbone_sim.onnx
└── nanotrack_head_sim.onnx
```

## Video Processing

Put videos inside:

```text
videos/
```

Run:

```bash
python scripts/track_videos.py
```

Processed videos will be saved to:

```text
outputs/
```

## Image Testing

Put images inside:

```text
images/
```

Run:

```bash
python scripts/test_images.py
```

Results will be saved to:

```text
image_results/
```

## Features

* YOLO object detection
* NanoTrack tracking
* Kalman prediction
* SIFT ReID
* ID recovery
* Multiple object tracking
* ONNX NanoTrack support
* Video export

## Notes

The project requires OpenCV Contrib build because NanoTrack and SIFT are used.

Python 3.10+ recommended.
