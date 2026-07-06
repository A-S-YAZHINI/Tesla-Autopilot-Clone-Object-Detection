# Tesla Autopilot Clone - Object Detection using YOLOv8

## Project Overview

This project is a simplified Tesla Autopilot Clone that performs real-time object detection on images and videos using the YOLOv8 deep learning model. The KITTI dataset is used for testing and evaluation. The system detects road objects such as cars, pedestrians, trucks, buses, bicycles, and traffic signs.

## Objectives

- Load and preprocess the KITTI dataset.
- Perform object detection using YOLOv8.
- Detect objects in images and videos.
- Save annotated output images and videos.
- Evaluate the detection performance.

## Technologies Used

- Python 3.11
- YOLOv8 (Ultralytics)
- OpenCV
- NumPy
- Matplotlib

## Dataset

Dataset Used: KITTI Vision Benchmark Suite

Folder Structure:

```
Tesla_Autopilot_Clone
│
├── dataset
├── docs
├── models
├── outputs
├── screenshots
├── src
├── videos
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run

### Clone the repository

```bash
git clone <repository_link>
```

### Create Virtual Environment

```bash
python3.11 -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Image Detection

```bash
cd src
python yolo_detection.py
```

### Run Video Detection

```bash
python video_detection.py
```

### Run Batch Detection

```bash
python batch_detection.py
```

## Results

- Successfully detects vehicles, pedestrians, buses, trucks, bicycles, and other objects.
- Saves annotated images and videos.
- Works on both KITTI images and road-driving videos.

## Future Scope

- Lane detection
- Traffic sign recognition
- Distance estimation
- Object tracking
- Autonomous driving assistance

## Author

Yazhini Shanmugaganesh