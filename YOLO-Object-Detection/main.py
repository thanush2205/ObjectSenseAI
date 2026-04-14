import cv2
import os
from pathlib import Path

from ultralytics import YOLO

# Open-vocabulary classes used only when a YOLO-World fallback model is active.
# Finger-level detection is still best-effort; hand landmarks are better for exact finger counting.
WORLD_PROMPT_CLASSES = [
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


def load_prompt_classes():
    raw_classes = os.environ.get("YOLO_PROMPTS", "").strip()
    if raw_classes:
        parsed = [item.strip() for item in raw_classes.split(",") if item.strip()]
        if parsed:
            return parsed
    return WORLD_PROMPT_CLASSES


def resolve_model_path():
    override_model = os.environ.get("YOLO_MODEL")
    if override_model:
        override_path = Path(override_model)
        if override_path.exists():
            return str(override_path)

    stable_weights = Path("output/best.pt")
    if stable_weights.exists():
        return str(stable_weights)

    run_weights = Path("output/train/weights/best.pt")
    if run_weights.exists():
        return str(run_weights)

    world_model = Path(os.environ.get("YOLO_WORLD_MODEL", "yolov8s-world.pt"))
    if world_model.exists():
        return str(world_model)

    return os.environ.get("YOLO_FALLBACK_MODEL", "yolov8m.pt")


def is_world_model(model_path):
    return "world" in Path(model_path).stem.lower()


model_path = resolve_model_path()
model = YOLO(model_path)
using_world_model = is_world_model(model_path)
prompt_classes = load_prompt_classes() if using_world_model else None

if using_world_model and hasattr(model, "set_classes"):
    model.set_classes(prompt_classes)

conf_threshold = 0.3
img_size = int(os.environ.get("YOLO_IMGSZ", "512"))
process_every_n = max(1, int(os.environ.get("YOLO_FRAME_SKIP", "2")))


def is_image_source(path):
    image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    return isinstance(path, str) and path.lower().endswith(image_extensions)


def get_label(class_id):
    names = getattr(model, "names", None)
    if hasattr(names, "get"):
        return names.get(
            class_id,
            prompt_classes[class_id]
            if using_world_model and prompt_classes and class_id < len(prompt_classes)
            else str(class_id),
        )
    if isinstance(names, list) and class_id < len(names):
        return names[class_id]
    if using_world_model and prompt_classes and class_id < len(prompt_classes):
        return prompt_classes[class_id]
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