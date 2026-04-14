import cv2
import os
from pathlib import Path
from ultralytics import YOLO

# Open-vocabulary classes to maximize what the app can label in a frame.
# Finger-level detection is still best-effort; hand landmarks are better for exact finger counting.
TARGET_CLASSES = [
    "person",
    "hand",
    "finger",
    "shirt",
    "t-shirt",
    "tshirt",
    "jacket",
    "coat",
    "hoodie",
    "pants",
    "trousers",
    "jeans",
    "shorts",
    "skirt",
    "dress",
    "cap",
    "hat",
    "shoe",
    "sneaker",
    "bag",
    "backpack",
    "phone",
    "bottle",
    "cup",
]

def resolve_model_path():
    trained_weights = Path(os.environ.get("YOLO_MODEL", "output/train/weights/best.pt"))
    if trained_weights.exists():
        return str(trained_weights)

    fallback_weights = Path("yolov8s-world.pt")
    if fallback_weights.exists():
        return str(fallback_weights)

    return os.environ.get("YOLO_FALLBACK_MODEL", "yolov8m.pt")


model_path = resolve_model_path()
model = YOLO(model_path)

if hasattr(model, "set_classes"):
    model.set_classes(TARGET_CLASSES)

conf_threshold = 0.3
img_size = int(os.environ.get("YOLO_IMGSZ", "512"))
process_every_n = max(1, int(os.environ.get("YOLO_FRAME_SKIP", "2")))



def is_image_source(path):
    image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    return isinstance(path, str) and path.lower().endswith(image_extensions)


def get_label(class_id):
    if class_id < len(TARGET_CLASSES):
        return TARGET_CLASSES[class_id]
    if hasattr(model.names, "get"):
        return model.names.get(class_id, str(class_id))
    return str(class_id)
# Load webcam (0) OR use video file path via env var.
source = os.environ.get("YOLO_SOURCE", "0")
if is_image_source(source):
    frame = cv2.imread(source)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {source}")

    results = model(frame, verbose=False, imgsz=img_size)[0]
    boxes = results.boxes
    person_count = 0

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            confidence = float(box.conf[0])
            if confidence < conf_threshold:
                continue

            class_id = int(box.cls[0])
            label = get_label(class_id)

            if label == "person":
                person_count += 1

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{label} {confidence:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

    print(f"Count of Person : {person_count}")

    os.makedirs("output", exist_ok=True)
    output_path = os.path.join("output", "annotated_image.jpg")
    cv2.putText(
        frame,
        f"Humans: {person_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2,
    )
    cv2.imwrite(output_path, frame)

    cv2.imshow("YOLO Object Detection", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    raise SystemExit(0)

if source.isdigit():
    cap = cv2.VideoCapture(int(source))
else:
    cap = cv2.VideoCapture(source)

frame_index = 0
last_boxes = None

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_index += 1

        if frame_index % process_every_n == 0 or last_boxes is None:
            results = model(frame, verbose=False, imgsz=img_size)[0]
            last_boxes = results.boxes

        boxes = last_boxes

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                confidence = float(box.conf[0])
                if confidence < conf_threshold:
                    continue

                class_id = int(box.cls[0])
                label = get_label(class_id)

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, f"{label} {confidence:.2f}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0,255,0),
                            2)

        cv2.putText(
            frame,
            f"model={os.path.basename(model_path)} imgsz={img_size} skip={process_every_n}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 255),
            2,
        )

        cv2.imshow("YOLO Object Detection", frame)

        # press ESC to exit
        if cv2.waitKey(1) == 27:
            break
except KeyboardInterrupt:
    pass

cap.release()
cv2.destroyAllWindows()
