"""Dataset download and data.yaml path verification utilities for YOLO11 tasks."""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path
import yaml
from roboflow import Roboflow
from roboflow.config import load_roboflow_api_key


DATASETS_CONFIG = {
    "fire_smoke": {
        "workspace": "gfo-fc1de",
        "project": "fire-and-smoke-detector-yykya",
        "version": 14,
        "dir": Path("datasets/fire_smoke"),
    },
    "neural_ocean": {
        "workspace": "neural-ocean",
        "project": "neural_ocean",
        "version": 3,
        "dir": Path("datasets/neural_ocean"),
    },
}


def fix_data_yaml(dataset_dir: Path) -> Path:
    """Resolve and normalize paths inside data.yaml so Ultralytics finds all splits."""
    yaml_candidates = list(dataset_dir.rglob("data.yaml"))
    if not yaml_candidates:
        raise FileNotFoundError(f"No data.yaml found inside {dataset_dir.resolve()}")

    yaml_path = yaml_candidates[0]
    root_dir = yaml_path.parent.resolve()

    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    data["path"] = str(root_dir)
    for key, split_folder in [("train", "train"), ("val", "valid"), ("test", "test")]:
        split_images = root_dir / split_folder / "images"
        alt_images = root_dir / ("val" if split_folder == "valid" else split_folder) / "images"
        if split_images.exists():
            data[key] = f"{split_folder}/images"
        elif alt_images.exists():
            data[key] = f"{alt_images.parent.name}/images"

    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

    print(f"Updated {yaml_path}:")
    print(f"  path:  {data.get('path')}")
    print(f"  train: {data.get('train')}")
    print(f"  val:   {data.get('val')}")
    print(f"  test:  {data.get('test')}")
    print(f"  nc:    {data.get('nc')} | names: {data.get('names')}")
    return yaml_path


def extract_zip_if_present(target_dir: Path, zip_path: Path | None = None) -> bool:
    """Extract a manually downloaded Roboflow ZIP archive into target_dir if found."""
    if zip_path and zip_path.exists():
        target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
        return True
    return False


def download_from_roboflow(task_name: str, api_key: str | None = None) -> Path:
    """Download a configured Roboflow dataset in YOLO11 format and fix data.yaml."""
    cfg = DATASETS_CONFIG[task_name]
    target_dir = cfg["dir"]
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    rf = Roboflow(api_key=api_key) if api_key else Roboflow()
    project = rf.workspace(cfg["workspace"]).project(cfg["project"])
    version = project.version(cfg["version"])
    version.download("yolov11", location=str(target_dir), overwrite=True)
    return fix_data_yaml(target_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Roboflow YOLO datasets and fix data.yaml.")
    parser.add_argument("--task", choices=["fire_smoke", "neural_ocean", "all"], default="all")
    parser.add_argument("--api-key", default=os.environ.get("ROBOFLOW_API_KEY", ""))
    parser.add_argument("--fix-only", action="store_true", help="Only fix existing data.yaml files.")
    args = parser.parse_args()

    resolved_key = args.api_key or load_roboflow_api_key()
    tasks = list(DATASETS_CONFIG.keys()) if args.task == "all" else [args.task]
    for task in tasks:
        target_dir = DATASETS_CONFIG[task]["dir"]
        if args.fix_only or (target_dir.exists() and list(target_dir.rglob("data.yaml"))):
            fix_data_yaml(target_dir)
        elif resolved_key:
            download_from_roboflow(task, resolved_key)
        else:
            raise SystemExit(
                f"Dataset for '{task}' not found in {target_dir}. "
                "Run `python -c \"import roboflow; roboflow.login()\"` or pass --api-key."
            )


if __name__ == "__main__":
    main()
