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

## Dataset Setup: Objects365 + Open Images V7
Use Objects365 as the main dataset, then add Open Images V7 for extra variety.

Recommended layout after conversion to YOLO format:
datasets/merged_daily_objects/
  images/
    train/
    val/
  labels/
    train/
    val/

Best practice:
1. Convert both datasets into the same YOLO label format.
2. Merge only the classes you actually want to detect.
3. Keep one shared label map so the same class name always uses the same ID.
4. Fine-tune again on your own camera images for the best final accuracy.

Objects365 gives strong everyday-object detection, while Open Images V7 adds broader variety and long-tail objects.

## Training Your Own Model
1. Copy `data.yaml.example` to `data.yaml` and update the dataset path.
2. Put the merged Objects365 + Open Images V7 images and labels into the train/val folders.
3. Run training:
   python train.py --data data.yaml --model yolov8l.pt --imgsz 768 --epochs 150
4. The best weights will be saved to `output/train/weights/best.pt` and copied to `output/best.pt`.
5. `main.py` will automatically use `output/best.pt` or `output/train/weights/best.pt` if they exist.

You can override the model path with:
set YOLO_MODEL=output/best.pt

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
- Slow performance: close other apps or switch to a lighter model like `yolov8m.pt`
