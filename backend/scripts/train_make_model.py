from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a YOLO classification model on a labelled Pakistani vehicle crop dataset.")
    parser.add_argument("--data", required=True, help="Folder containing train/ and val/ class subfolders.")
    parser.add_argument("--model", default="yolo11n-cls.pt", help="Ultralytics classification checkpoint to fine-tune.")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="", help="Use cpu, 0, or another supported device. Empty lets Ultralytics choose.")
    parser.add_argument("--name", default="pakistani-make-model")
    args = parser.parse_args()
    data = Path(args.data).resolve()
    if not (data / "train").is_dir() or not (data / "val").is_dir():
        raise SystemExit("Dataset must contain train/<class>/ and val/<class>/ directories.")
    model = YOLO(args.model)
    model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device or None, project="runs/classify", name=args.name, exist_ok=True, patience=8, plots=True)
    best = Path("runs/classify") / args.name / "weights" / "best.pt"
    print(f"Training finished. Best checkpoint: {best}")
    print("Set PAKISTAN_MAKE_MODEL_WEIGHTS to this checkpoint path in the API environment after reviewing validation results.")


if __name__ == "__main__":
    main()
