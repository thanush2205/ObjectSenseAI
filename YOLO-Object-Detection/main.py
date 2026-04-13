import cv2
from ultralytics import YOLO

# Load YOLOv8m model (downloads yolov8m.pt if missing)
model = YOLO("yolov8m.pt")
conf_threshold = 0.3

# Load webcam (0) OR use video file
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width, _ = frame.shape

    results = model(frame, verbose=False)[0]
    boxes = results.boxes

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            confidence = float(box.conf[0])
            if confidence < conf_threshold:
                continue

            class_id = int(box.cls[0])
            label = model.names.get(class_id, str(class_id))

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, f"{label} {confidence:.2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0,255,0),
                        2)

    cv2.imshow("YOLO Object Detection", frame)

    # press ESC to exit
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
