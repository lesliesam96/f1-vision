# F1 Vision — Formula 1 Team Detection & Tracking

<a href="https://github.com/lesliesam96"><img src="https://raw.githubusercontent.com/lesliesam96/lesliesam96/8435982063e13874a747ebf7523bd88e718faa98/assets/samanthapeak-banner.png" width="640" alt="SamanthaPeak — Intelligence. Engineered for Trust."></a>


A computer vision system that detects Formula 1 cars in images and video, identifies each car's team by its livery, and tracks cars across video frames.

Built with YOLOv8 (object detection) and ByteTrack (multi-object tracking).

## What it does

- **Detects** F1 cars in an image or video
- **Classifies** each car by team (10 current teams) from its livery
- **Tracks** cars across frames with stable IDs (ByteTrack)
- **Demo mode** that auto-pauses on strong multi-car detections so labels are readable

## Demo

![F1 detection and tracking demo](assets/demo.png)

*The model detecting and tracking F1 cars by team (demo footage source: YouTube, for demonstration only).*

## Teams recognized

Alfa Romeo, AlphaTauri, Alpine, Aston Martin, Ferrari, Haas, McLaren, Mercedes, Red Bull Racing, Williams

## Results

The model was trained on ~5,900 annotated images (50 epochs, early-stopped at 32).

| Metric | Score |
|--------|-------|
| mAP@50 | 0.958 |
| mAP@50-95 | 0.805 |

Every team scores above 0.93 mAP@50 individually. Best-performing: Red Bull Racing (0.978), Haas (0.974), Aston Martin (0.970).

## Tech stack

- **YOLOv8** (Ultralytics) for object detection
- **ByteTrack** for multi-object tracking
- **PyTorch** for training (Apple MPS locally, CUDA on Colab)
- **OpenCV** for video processing
- **Python**

## Project structure

    f1-vision/
    ├── src/
    │   ├── config.py        # paths, model, class names
    │   └── detector.py      # F1Detector class
    ├── scripts/
    │   ├── detect_image.py  # detect on a single image
    │   ├── detect_video.py  # detect + track on video
    │   └── demo_video.py    # demo with auto-pause
    ├── notebooks/
    │   └── train_f1_detector.ipynb
    └── models/              # trained weights (not tracked)

## Setup

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

## Usage

Detect on an image:

    python scripts/detect_image.py --image data/test.png

Detect and track on a video:

    python scripts/detect_video.py --video data/race.mp4

## Training

Training is done in `notebooks/train_f1_detector.ipynb`, which runs locally (Apple Silicon MPS) or on Google Colab (free GPU). The trained weights are saved as `models/f1_detector.pt`.

## Dataset

F1 Car Recognition by Yoav Fogel, from Roboflow Universe, licensed under CC BY 4.0.
https://universe.roboflow.com/yoav-fogel-yia3f/f1-car-recognition

## Limitations

The model performs best on clear, close-up side or three-quarter views similar to its training data. Cars that are far away, heavily motion-blurred, or filmed from unusual angles may be missed or mislabeled. It is trained only on F1 cars, so it will force-fit any other vehicle into one of the 10 team classes.

## License

Code released under the MIT License. Dataset under CC BY 4.0 (see credit above).
