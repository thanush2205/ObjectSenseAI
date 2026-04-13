# YOLO Object Detection using YOLOv8m

## Features
- Real-time object detection
- Detects 80+ objects (COCO dataset)
- Webcam + image support

## Tech Stack
- OpenCV
- Ultralytics YOLOv8
- Python

## Project Structure
- yolov8m.pt (downloaded)
- main.py
- input/
- output/

## Setup
1. Install requirements:
   pip install ultralytics opencv-python
2. Download and place this file in the root folder:
   - yolov8m.pt
   (It can also auto-download on first run.)

## How to Run
python main.py

## Test with Image
Replace this line in main.py:
cap = cv2.VideoCapture(0)

With:
frame = cv2.imread("input/image.jpg")

Then remove the loop and display once.

## Common Errors
- File not found: check filenames and ensure files are in the root folder
- Webcam not opening: try cv2.VideoCapture(1)
- Slow performance: close other apps (YOLOv8m is heavy)
