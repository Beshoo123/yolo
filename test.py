"""Inference script to test a trained YOLO11 model on new images or videos."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
from ultralytics import YOLO


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def find_latest_best_weights() -> Path:
    """Locate the most recently modified best.pt inside runs/detect."""
    candidates = sorted(
        Path("runs/detect").glob("**/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("No trained best.pt found in runs/detect. Pass --weights explicitly.")
    return candidates[0]


def run_inference(
    weights: Path,
    source: Path,
    output_dir: Path,
    conf: float = 0.25,
    imgsz: int = 640,
) -> None:
    """Run YOLO11 prediction on images or video and save annotated outputs."""
    if not source.exists():
        raise FileNotFoundError(f"Input source not found: {source}")

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))
    output_dir.mkdir(parents=True, exist_ok=True)

    is_video = source.is_file() and source.suffix.lower() in VIDEO_EXTS
    results = model.predict(
        source=str(source),
        conf=conf,
        imgsz=imgsz,
        device=device,
        stream=is_video,
        save=True,
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
    )

    for idx, res in enumerate(results):
        src_name = Path(res.path).name
        if not is_video or idx % 50 == 0:
            detections = [
                f"{model.names[int(b.cls[0])]} ({float(b.conf[0]):.2f})"
                for b in res.boxes
            ]
            summary = ", ".join(detections) if detections else "No detections"
            print(f"[{src_name}] -> {summary}")

    print(f"Annotated predictions saved under: {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test trained YOLO11 model on new images or videos.")
    parser.add_argument("--weights", type=Path, default=None, help="Path to trained best.pt weights.")
    parser.add_argument("--source", type=Path, default=Path("test_images"), help="Image file, folder, or video.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/test_predictions"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    weights = args.weights if args.weights else find_latest_best_weights()
    print(f"Using weights: {weights}")
    run_inference(weights=weights, source=args.source, output_dir=args.output_dir, conf=args.conf, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
