import argparse
from shutil import copy2
from pathlib import Path

from ultralytics import YOLO


def build_parser():
    parser = argparse.ArgumentParser(description="Train a YOLO detector on custom data.")
    parser.add_argument("--data", default="data.yaml", help="Path to the Ultralytics dataset YAML file.")
    parser.add_argument("--model", default="yolov8l.pt", help="Base model checkpoint to fine-tune.")
    parser.add_argument("--epochs", type=int, default=150, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=768, help="Training image size.")
    parser.add_argument("--batch", type=int, default=-1, help="Batch size, or -1 for auto.")
    parser.add_argument("--device", default=None, help="CUDA device index, 'cpu', or leave blank for auto.")
    parser.add_argument("--project", default="output", help="Directory where training runs are saved.")
    parser.add_argument("--name", default="train", help="Run name inside the project directory.")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience.")
    parser.add_argument("--workers", type=int, default=8, help="Number of data loader workers.")
    parser.add_argument("--cache", action="store_true", help="Cache images for faster training.")
    parser.add_argument("--exist-ok", action="store_true", help="Reuse the run directory if it already exists.")
    parser.add_argument("--close-mosaic", type=int, default=10, help="Disable mosaic augmentation for the last N epochs.")
    parser.add_argument("--optimizer", default="auto", help="Optimizer to use during training.")
    parser.add_argument("--cos-lr", action="store_true", help="Use cosine learning rate scheduling.")
    parser.add_argument("--mosaic", type=float, default=0.7, help="Mosaic augmentation probability.")
    parser.add_argument("--copy-paste", type=float, default=0.1, help="Copy-paste augmentation probability.")
    parser.add_argument("--degrees", type=float, default=2.0, help="Random rotation degrees.")
    parser.add_argument("--translate", type=float, default=0.1, help="Random translation fraction.")
    parser.add_argument("--scale", type=float, default=0.5, help="Random scale fraction.")
    parser.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip probability.")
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
        close_mosaic=args.close_mosaic,
        optimizer=args.optimizer,
        cos_lr=args.cos_lr,
        mosaic=args.mosaic,
        copy_paste=args.copy_paste,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        fliplr=args.fliplr,
    )

    save_dir = Path(model.trainer.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    stable_best = Path(args.project) / "best.pt"
    if best_weights.exists():
        stable_best.parent.mkdir(parents=True, exist_ok=True)
        copy2(best_weights, stable_best)
    print(f"Training complete: {save_dir}")
    print(f"Best weights: {best_weights}")
    if stable_best.exists():
        print(f"Stable best copy: {stable_best}")
    return train_results


if __name__ == "__main__":
    main()