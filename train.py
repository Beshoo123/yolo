"""Memory-safe YOLO11 training script tuned for RTX 4050 (6 GB VRAM) and 8 GB system RAM."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import torch
from ultralytics import YOLO

from prepare_data import DATASETS_CONFIG, fix_data_yaml


PRESETS = {
    "fire_smoke": {
        "model": "yolo11n.pt",
        "epochs": 50,
        "imgsz": 640,
        "batch": 8,
        "optimizer": "auto",
        "lr0": 0.01,
        "patience": 15,
        "name": "fire_smoke_yolo11n",
    },
    "neural_ocean": {
        "model": "yolo11s.pt",
        "epochs": 60,
        "imgsz": 832,
        "batch": 4,
        "optimizer": "SGD",
        "lr0": 0.002,
        "patience": 10,
        "name": "neural_ocean_yolo11s",
    },
}


def train_yolo(
    data_yaml: Path,
    model_weights: str,
    epochs: int,
    imgsz: int,
    batch: int,
    optimizer: str,
    lr0: float,
    patience: int,
    run_name: str,
    project_dir: str = "runs/detect",
) -> Path:
    """Train a YOLO11 detection model with memory-safe settings and return best.pt path."""
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training {model_weights} on device={device} (CUDA={torch.cuda.is_available()})")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()
    gc.collect()

    model = YOLO(model_weights)
    results = model.train(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        optimizer=optimizer,
        lr0=lr0,
        patience=patience,
        device=device,
        workers=0,      # Avoid multi-worker RAM overhead on 8 GB Windows host
        cache=False,    # Do not preload dataset images into system RAM
        amp=True,       # Mixed precision reduces VRAM usage on RTX 4050
        project=project_dir,
        name=run_name,
        exist_ok=True,
        plots=True,
    )

    save_dir = Path(results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    print(f"Training completed. Results saved to: {save_dir}")
    print(f"Best weights: {best_weights}")
    return best_weights


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO11 custom object detector.")
    parser.add_argument("--task", choices=["fire_smoke", "neural_ocean"], default="fire_smoke")
    parser.add_argument("--data", type=Path, default=None, help="Explicit path to data.yaml.")
    parser.add_argument("--model", default=None, help="Pretrained YOLO11 checkpoint (e.g., yolo11n.pt, yolo11s.pt).")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--optimizer", default=None)
    parser.add_argument("--lr0", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    preset = PRESETS[args.task]
    data_yaml = args.data if args.data else fix_data_yaml(DATASETS_CONFIG[args.task]["dir"])

    train_yolo(
        data_yaml=data_yaml,
        model_weights=args.model or preset["model"],
        epochs=args.epochs or preset["epochs"],
        imgsz=args.imgsz or preset["imgsz"],
        batch=args.batch or preset["batch"],
        optimizer=args.optimizer or preset["optimizer"],
        lr0=args.lr0 or preset["lr0"],
        patience=args.patience or preset["patience"],
        run_name=args.name or preset["name"],
    )


if __name__ == "__main__":
    main()
