# YOLO Object Detection using YOLO-World

## Features
- Real-time object detection
- Open-vocabulary prompts for clothing and hand-related objects
- Webcam + image support

## Tech Stack
- OpenCV
- Ultralytics YOLO-World / YOLOv8
- Python

## Project Structure
- yolov8s-world.pt (downloaded)
- main.py
- input/
- output/

## Setup
1. Install requirements:
   pip install ultralytics opencv-python
2. The app will auto-download `yolov8s-world.pt` on first run.

## Training Your Own Model
1. Copy `data.yaml.example` to `data.yaml` and update the dataset paths.
2. Put images and labels into the train/val folders referenced by `data.yaml`.
3. Run training:
   python train.py --data data.yaml --model yolov8m.pt --imgsz 640 --epochs 100
4. The best weights will be saved to `output/train/weights/best.pt`.
5. `main.py` will automatically use `output/train/weights/best.pt` if it exists.

You can override the model path with:
set YOLO_MODEL=output/train/weights/best.pt

## What It Detects
- The default prompt list includes things like person, hand, finger, shirt, t-shirt, pants, jeans, cap, hat, shoe, bag, phone, bottle, and cup.
- Finger detection is best-effort. For exact finger counting, use a dedicated hand-landmark model.

## How to Run
python main.py

## Test with Image
Replace the webcam source in main.py:
cap = cv2.VideoCapture(0)

With:
frame = cv2.imread("input/image.jpg")

Then remove the loop and display once.

## Common Errors
- File not found: check filenames and ensure files are in the root folder
- Webcam not opening: try cv2.VideoCapture(1)
- Slow performance: close other apps or switch to a lighter world model if needed
