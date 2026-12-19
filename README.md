# YOLO11 Computer Vision Assignment

Four practical computer vision tasks built with **Ultralytics YOLO11**, **OpenCV**, and **Roboflow**.

## Tasks Covered
1. **Fire and Smoke Detection (`student_name_fire_smoke_detection.ipynb`)**  
   Custom `yolo11n` object detector trained for 50 epochs (`imgsz=640`) on Roboflow `fire-and-smoke-detector-yykya` (v14).
2. **Object Counting in Video (`student_name_object_counting.ipynb`, `subtask2_object_counting.py`)**  
   Vehicle tracking and line-crossing counting using `yolo11n.pt` and `ultralytics.solutions.ObjectCounter`.
3. **VisionEye Object Mapping (`student_name_visioneye_mapping.ipynb`, `subtask3_visioneye.py`)**  
   Class-filtered (`person`, `car`) visual focal-point mapping using `yolo11n.pt` and `ultralytics.solutions.VisionEye`.
4. **Custom Object Detection on Neural Ocean (`student_name_neural_ocean_detection.ipynb`)**  
   Custom `yolo11s` detector trained for 60 epochs (`imgsz=832`, `SGD`, `lr0=0.002`, `patience=10`) on Roboflow `neural_ocean` (v3) and evaluated on unseen images in `test_images/`.

## Project Structure
- `prepare_data.py` — Downloads Roboflow datasets and normalizes `data.yaml` paths.
- `train.py` — Memory-safe YOLO11 training script (`workers=0`, `cache=False`, `amp=True`).
- `test.py` — Runs inference with trained `best.pt` weights on new images or videos.
- `subtask2_object_counting.py` — Standalone script for Subtask 2.
- `subtask3_visioneye.py` — Standalone script for Subtask 3.
- `student_name_*.ipynb` — Executed Jupyter notebooks with markdown explanations and outputs.
- `test_images/` — Sample test images for Subtask 4 inference.

## Setup & Usage
```bash
# 1. Install PyTorch (CUDA 12.6) and project dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# 2. Authenticate with Roboflow and download datasets
export ROBOFLOW_API_KEY="YOUR_API_KEY"   # PowerShell: $env:ROBOFLOW_API_KEY="YOUR_API_KEY"
python prepare_data.py --task all

# 3. Train custom models
python train.py --task fire_smoke
python train.py --task neural_ocean

# 4. Run inference on new images or videos
python test.py --weights runs/detect/runs/detect/fire_smoke_yolo11n/weights/best.pt --source videos/fire_smoke_demo.mp4 --conf 0.30 --imgsz 640
python test.py --weights runs/detect/runs/detect/neural_ocean_yolo11s/weights/best.pt --source test_images --conf 0.25 --imgsz 832
```

> **Note:** Large folders (`datasets/`, `videos/`, `outputs/`, `runs/`) and `.pt` weights are excluded via `.gitignore` so the repository stays lightweight for GitHub.
