import argparse
from pathlib import Path

from ultralytics import YOLO


def build_parser():
    parser = argparse.ArgumentParser(description="Train a YOLO detector on custom data.")
    parser.add_argument("--data", default="data.yaml", help="Path to the Ultralytics dataset YAML file.")
    parser.add_argument("--model", default="yolov8m.pt", help="Base model checkpoint to fine-tune.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=-1, help="Batch size, or -1 for auto.")
    parser.add_argument("--device", default=None, help="CUDA device index, 'cpu', or leave blank for auto.")
    parser.add_argument("--project", default="output", help="Directory where training runs are saved.")
    parser.add_argument("--name", default="train", help="Run name inside the project directory.")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience.")
    parser.add_argument("--workers", type=int, default=8, help="Number of data loader workers.")
    parser.add_argument("--cache", action="store_true", help="Cache images for faster training.")
    parser.add_argument("--exist-ok", action="store_true", help="Reuse the run directory if it already exists.")
    return parser


def main():
    args = build_parser().parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset config not found: {data_path}. Create it from data.yaml.example and point it at your images."
        )

    model = YOLO(args.model)
    train_results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=args.patience,
        workers=args.workers,
        cache=args.cache,
        exist_ok=args.exist_ok,
    )

    save_dir = Path(model.trainer.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    print(f"Training complete: {save_dir}")
    print(f"Best weights: {best_weights}")
    return train_results


if __name__ == "__main__":
    main()