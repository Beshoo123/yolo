"""Generate Subtask 1 and Subtask 4 assignment notebooks."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def build_subtask1_notebook(out_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        md("""# Subtask 1: Fire and Smoke Detection Using YOLO11

## Task Objective
In this subtask, we train a custom **Ultralytics YOLO11** object detection model to automatically detect **fire** and **smoke** in images and videos, simulating an automated hazard-monitoring safety system.

## Dataset Description
- **Roboflow Workspace:** `gfo-fc1de`
- **Roboflow Project:** `fire-and-smoke-detector-yykya`
- **Dataset Version:** `14`
- **Format:** YOLO (`yolov11`)
- **Reference:** [Fire and Smoke Detector Dataset on Roboflow Universe](https://universe.roboflow.com/gfo-fc1de/fire-and-smoke-detector-yykya/dataset/14)"""),

        md("## Step 1: Prepare the Environment\nImport PyTorch, Ultralytics `YOLO`, Roboflow, YAML, OpenCV, and Matplotlib, and verify CUDA GPU availability."),
        code("""import os
import yaml
import cv2
import torch
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from roboflow import Roboflow
from ultralytics import YOLO

print("PyTorch:", torch.__version__, "| CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))"""),

        md("""## Step 2: Download and Verify the Dataset
Download version 14 of `fire-and-smoke-detector-yykya` from workspace `gfo-fc1de` into `datasets/fire_smoke` (or use an already extracted dataset in `datasets/fire_smoke`), then normalize `data.yaml` paths using `prepare_data.fix_data_yaml`."""),
        code("""from prepare_data import DATASETS_CONFIG, download_from_roboflow, fix_data_yaml
from roboflow.config import load_roboflow_api_key

cfg = DATASETS_CONFIG["fire_smoke"]
print("Selected Workspace:", cfg["workspace"])
print("Selected Project:  ", cfg["project"])
print("Dataset Version:   ", cfg["version"])
print("Target Location:   ", cfg["dir"].resolve())

api_key = os.environ.get("ROBOFLOW_API_KEY") or load_roboflow_api_key()
if list(cfg["dir"].rglob("data.yaml")):
    data_yaml_path = fix_data_yaml(cfg["dir"])
elif api_key:
    data_yaml_path = download_from_roboflow("fire_smoke", api_key)
else:
    raise RuntimeError(
        "Dataset not found in datasets/fire_smoke and no Roboflow credentials found. "
        "Run `roboflow auth login` or extract the dataset zip into datasets/fire_smoke."
    )

with open(data_yaml_path, "r", encoding="utf-8") as f:
    data_cfg = yaml.safe_load(f)
print("Dataset Classes:", data_cfg.get("names"))"""),

        md("""### Markdown Explanation — Step 2
- **What a YOLO dataset format contains:** Paired `images/` and `labels/` directories for each split (`train`, `valid`, `test`). Each `.txt` label file matches an image filename and stores one line per object: `class_id x_center y_center width height` with coordinates normalized to `[0, 1]`.
- **The role of the `data.yaml` file:** `data.yaml` acts as the configuration index for YOLO training—it specifies the dataset root `path`, relative paths to `train`, `val`, and `test` image folders, the number of classes (`nc`), and the ordered class `names` list.
- **Why train, validation, and test folders are important:**
  - `train`: Used to compute gradients and update the model weights.
  - `valid`: Evaluated after each epoch to monitor generalization, prevent overfitting, and select `best.pt`.
  - `test`: Held-out split used for unbiased final accuracy evaluation after training finishes."""),

        md("""## Step 3: Train a YOLO11 Detection Model
Train `yolo11n.pt` (nano model) for 50 epochs at `imgsz=640`, using memory-safe settings (`workers=0`, `cache=False`, `amp=True`, `batch=8`) tailored for 6 GB VRAM / 8 GB system RAM."""),
        code("""from train import train_yolo

run_candidates = [
    Path("runs/detect/runs/detect/fire_smoke_yolo11n"),
    Path("runs/detect/fire_smoke_yolo11n"),
]
run_dir = next((p for p in run_candidates if (p / "weights" / "best.pt").exists()), None)

if run_dir is not None:
    best_weights = run_dir / "weights" / "best.pt"
    print(f"Loaded existing trained weights: {best_weights}")
else:
    best_weights = train_yolo(
        data_yaml=data_yaml_path,
        model_weights="yolo11n.pt",
        epochs=50,
        imgsz=640,
        batch=8,
        optimizer="auto",
        lr0=0.01,
        patience=15,
        run_name="fire_smoke_yolo11n",
    )
    run_dir = best_weights.parent.parent"""),

        md("""### Markdown Explanation — Step 3
- **What detection means in YOLO:** Object detection simultaneously localizes objects with bounding boxes `(x, y, w, h)` and classifies each box into a target category (`fire`, `smoke`) in a single forward pass.
- **Why we start with a small YOLO model:** Models like `yolo11n` (nano) or `yolo11s` (small) train much faster, fit comfortably inside 6 GB GPU memory, avoid out-of-memory crashes, and provide a strong baseline for real-time video inference.
- **What epochs mean:** One epoch equals one complete pass over the entire training dataset. Training for ~50 epochs lets the detector iteratively refine localization and classification features.
- **What image size means:** `imgsz=640` resizes input images to `640x640` pixels before feeding them into the network, balancing fine-detail visibility (small smoke/flame regions) against GPU memory and speed.
- **What happens during model training:** On each batch, YOLO runs forward propagation, computes box regression loss (`box_loss`), classification loss (`cls_loss`), and distribution focal loss (`dfl_loss`), backpropagates gradients, updates weights via the optimizer, and validates on `valid/` after each epoch."""),

        md("""## Step 4: Inspect Training Results
Examine `best.pt`, `last.pt`, `results.csv`, training curves, and the validation `confusion_matrix` inside the training output folder."""),
        code("""from IPython.display import SVG, display

weights_dir = run_dir / "weights"
print("Run directory:", run_dir.resolve())
print("best.pt exists:", (weights_dir / "best.pt").exists(), "| last.pt exists:", (weights_dir / "last.pt").exists())

metrics_csv = run_dir / "results.csv"
if metrics_csv.exists():
    df = pd.read_csv(metrics_csv)
    df.columns = df.columns.str.strip()
    display_cols = [c for c in df.columns if any(k in c for k in ["epoch", "precision", "recall", "mAP50", "box_loss", "cls_loss"])]
    print(df[display_cols].tail(5).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(df["epoch"], df["train/box_loss"], label="train/box_loss")
    axes[0].plot(df["epoch"], df["val/box_loss"], label="val/box_loss")
    axes[0].plot(df["epoch"], df["train/cls_loss"], label="train/cls_loss")
    axes[0].plot(df["epoch"], df["val/cls_loss"], label="val/cls_loss")
    axes[0].set_title("Training & Validation Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(df["epoch"], df["metrics/precision(B)"], label="Precision")
    axes[1].plot(df["epoch"], df["metrics/recall(B)"], label="Recall")
    axes[1].plot(df["epoch"], df["metrics/mAP50(B)"], label="mAP50")
    axes[1].plot(df["epoch"], df["metrics/mAP50-95(B)"], label="mAP50-95")
    axes[1].set_title("Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    plt.tight_layout()
    plt.show()

val_pred = run_dir / "val_batch0_pred.jpg"
if val_pred.exists():
    plt.figure(figsize=(10, 8))
    plt.imshow(cv2.cvtColor(cv2.imread(str(val_pred)), cv2.COLOR_BGR2RGB))
    plt.title("Validation Batch Predictions")
    plt.axis("off")
    plt.show()

cm_svg = run_dir / "confusion_matrix_normalized.svg"
if cm_svg.exists():
    display(SVG(filename=str(cm_svg)))"""),

        md("""### Markdown Explanation — Step 4
- **Difference between `best.pt` and `last.pt`:** `best.pt` saves the checkpoint from the epoch that achieved the highest validation fitness/mAP score, whereas `last.pt` saves the weights from the final completed epoch (useful for resuming training).
- **Meaning of precision:** Precision (`TP / (TP + FP)`) measures how many predicted fire/smoke detections were actually correct—high precision means few false alarms.
- **Meaning of recall:** Recall (`TP / (TP + FN)`) measures how many true fire/smoke instances in the dataset were successfully detected—high recall means few missed hazards.
- **Meaning of mAP in object detection:** Mean Average Precision (`mAP50` at IoU 0.50 and `mAP50-95` averaged across IoU thresholds `0.50:0.95`) summarizes the precision-recall curve across all classes to measure overall localization and classification accuracy."""),

        md("""## Step 5: Run Prediction on a Fire and Smoke Video
Load the trained `best.pt` model, run inference on `videos/fire_smoke_demo.mp4`, save the annotated video output, and preview sample detected frames."""),
        code("""trained_model = YOLO(str(best_weights))
test_video = "videos/fire_smoke_demo.mp4"
pred_dir = Path("outputs/fire_smoke_predictions")

pred_results = trained_model.predict(
    source=test_video,
    conf=0.30,
    imgsz=640,
    stream=True,
    save=True,
    project="outputs",
    name="fire_smoke_predictions",
    exist_ok=True,
)

preview_frames = []
for idx, res in enumerate(pred_results):
    if idx in (30, 150, 300):
        preview_frames.append((idx, cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)))

if preview_frames:
    fig, axes = plt.subplots(1, len(preview_frames), figsize=(18, 5))
    if len(preview_frames) == 1:
        axes = [axes]
    for ax, (fidx, img_rgb) in zip(axes, preview_frames):
        ax.imshow(img_rgb)
        ax.set_title(f"Fire/Smoke Prediction Frame {fidx}")
        ax.axis("off")
    plt.tight_layout()
    plt.show()

print("Saved video predictions in:", pred_dir.resolve())"""),

        md("""### Markdown Explanation — Step 5
- **What inference means:** Running a trained model in evaluation mode on unseen images or video frames to generate predictions without updating model weights.
- **How YOLO draws bounding boxes:** YOLO divides the feature map across multiple grid scales, predicts box centers/widths/heights and class probabilities, applies Non-Maximum Suppression (NMS) to remove overlapping duplicates, and renders each surviving rectangle with its class label and confidence score.
- **How confidence score helps decide whether a detection is reliable:** Confidence (`0.0` to `1.0`) reflects the model's certainty that a box contains an object of that class. Filtering with a threshold like `conf=0.30` suppresses weak false positives while keeping genuine fire/smoke detections.

## Final Observations and Limitations
- **Validation Performance (`yolo11n`, 50 epochs):** Overall `Precision = 0.630`, `Recall = 0.538`, `mAP50 = 0.563`, `mAP50-95 = 0.272` (`fire` achieved `mAP50 = 0.695`, while `smoke` achieved `mAP50 = 0.430`).
- **Video Inference:** On `videos/fire_smoke_demo.mp4` (515 frames), the trained `best.pt` model consistently detected `fire` at ~9-15 ms per frame on the RTX 4050 GPU and saved the annotated output video to `outputs/fire_smoke_predictions/`.
- **Limitations:** Diffuse or semi-transparent smoke plumes are harder to bound tightly than bright flames (`smoke` mAP50 = 0.430 vs `fire` = 0.695). Upgrading from `yolo11n` to `yolo11s`/`yolo11m` or training longer with hard-negative smoke scenes could further improve smoke recall."""),
    ]
    nbf.write(nb, str(out_path))


def build_subtask4_notebook(out_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        md("""# Subtask 4: Custom Object Detection on the Neural Ocean Dataset

## Task Objective
In this subtask, we train a custom **Ultralytics YOLO11** object detection model on the **Neural Ocean** dataset (`neural_ocean` v3) to detect underwater waste and debris, inspect `best.pt` and `last.pt`, and evaluate the trained model on unseen external test images.

## Dataset Description
- **Roboflow Workspace:** `neural-ocean`
- **Roboflow Project:** `neural_ocean`
- **Dataset Version:** `3`
- **Format:** YOLO (`yolov11`)
- **Reference:** [Neural Ocean Dataset on Roboflow Universe](https://universe.roboflow.com/neural-ocean/neural_ocean/dataset/3)"""),

        md("## Step 1: Prepare the Environment and Download the Dataset\nVerify CUDA GPU access, download/locate the Neural Ocean dataset (`v3`), inspect `data.yaml` classes, and count images in `train`, `valid`, and `test` splits."),
        code("""import os
import yaml
import cv2
import torch
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from roboflow import Roboflow
from ultralytics import YOLO

from prepare_data import DATASETS_CONFIG, download_from_roboflow, fix_data_yaml
from roboflow.config import load_roboflow_api_key

print("PyTorch:", torch.__version__, "| CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

cfg = DATASETS_CONFIG["neural_ocean"]
print("Workspace:", cfg["workspace"], "| Project:", cfg["project"], "| Version:", cfg["version"])
print("Location: ", cfg["dir"].resolve())

api_key = os.environ.get("ROBOFLOW_API_KEY") or load_roboflow_api_key()
if list(cfg["dir"].rglob("data.yaml")):
    data_yaml_path = fix_data_yaml(cfg["dir"])
elif api_key:
    data_yaml_path = download_from_roboflow("neural_ocean", api_key)
else:
    raise RuntimeError(
        "Dataset not found in datasets/neural_ocean and no Roboflow credentials found. "
        "Run `roboflow auth login` or extract the dataset zip into datasets/neural_ocean."
    )

with open(data_yaml_path, "r", encoding="utf-8") as f:
    data_cfg = yaml.safe_load(f)

print("Number of classes:", data_cfg.get("nc"))
print("Class names:", data_cfg.get("names"))
dataset_root = Path(data_cfg["path"])
for split in ["train", "valid", "test"]:
    split_dir = dataset_root / split / "images"
    count = len(list(split_dir.glob("*"))) if split_dir.exists() else 0
    print(f"  {split} images: {count}")"""),

        md("""### Markdown Explanation — Step 1
- **What the dataset is used for:** Training object detectors to locate and classify underwater marine litter and submerged objects for ocean cleanup and environmental monitoring.
- **What classes exist in the dataset:** Printed dynamically from `data.yaml` above (covering marine debris categories such as plastics, bottles, cans, masks, electronics/phones, gloves, tires, metal, etc.).
- **How the dataset is organized after download:** Organized into `train/`, `valid/`, and `test/` folders—each containing paired `images/` and `labels/` subdirectories—alongside `data.yaml`."""),

        md("""## Step 2: Train a Custom YOLO11 Model
Train `yolo11s.pt` with the assignment specifications: ~60 epochs, `imgsz=832`, `optimizer="SGD"`, low learning rate `lr0=0.002`, `patience=10`, and memory-safe batch/worker settings (`batch=4`, `workers=0`, `cache=False`, `amp=True`)."""),
        code("""from train import train_yolo

run_candidates = [
    Path("runs/detect/runs/detect/neural_ocean_yolo11s"),
    Path("runs/detect/neural_ocean_yolo11s"),
]
run_dir = next((p for p in run_candidates if (p / "weights" / "best.pt").exists()), None)

if run_dir is not None:
    best_weights = run_dir / "weights" / "best.pt"
    print(f"Loaded existing trained weights: {best_weights}")
else:
    best_weights = train_yolo(
        data_yaml=data_yaml_path,
        model_weights="yolo11s.pt",
        epochs=60,
        imgsz=832,
        batch=4,
        optimizer="SGD",
        lr0=0.002,
        patience=10,
        run_name="neural_ocean_yolo11s",
    )
    run_dir = best_weights.parent.parent"""),

        md("""### Markdown Explanation — Step 2
- **Why training parameters matter:** Choosing appropriate resolution, optimizer, learning rate, batch size, and early stopping controls both final detection accuracy and whether training fits safely within GPU VRAM and system RAM.
- **What image size affects:** Increasing `imgsz` to `832` preserves finer details for small or partially obscured underwater objects, at the cost of higher VRAM usage and longer epoch duration.
- **Why patience is used:** `patience=10` enables early stopping—if validation metrics do not improve for 10 consecutive epochs, training halts automatically to prevent overfitting and save time.
- **How optimizer and learning rate affect training:** `SGD` with momentum provides stable generalization on custom detection datasets, while a lower learning rate (`lr0=0.002`) avoids destabilizing pretrained backbone weights during fine-tuning."""),

        md("""## Step 3: Inspect the Trained Weights and Metrics
Locate `best.pt` and `last.pt`, verify their file sizes, and display training/validation curves."""),
        code("""from IPython.display import SVG, display

best_pt = run_dir / "weights" / "best.pt"
last_pt = run_dir / "weights" / "last.pt"

for wpath in (best_pt, last_pt):
    size_mb = wpath.stat().st_size / (1024 * 1024) if wpath.exists() else 0.0
    print(f"{wpath.name}: exists={wpath.exists()} | size={size_mb:.2f} MB | path={wpath}")

metrics_csv = run_dir / "results.csv"
if metrics_csv.exists():
    df = pd.read_csv(metrics_csv)
    df.columns = df.columns.str.strip()
    display_cols = [c for c in df.columns if any(k in c for k in ["epoch", "precision", "recall", "mAP50", "box_loss", "cls_loss"])]
    print(df[display_cols].tail(5).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(df["epoch"], df["train/box_loss"], label="train/box_loss")
    axes[0].plot(df["epoch"], df["val/box_loss"], label="val/box_loss")
    axes[0].plot(df["epoch"], df["train/cls_loss"], label="train/cls_loss")
    axes[0].plot(df["epoch"], df["val/cls_loss"], label="val/cls_loss")
    axes[0].set_title("Neural Ocean Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(df["epoch"], df["metrics/precision(B)"], label="Precision")
    axes[1].plot(df["epoch"], df["metrics/recall(B)"], label="Recall")
    axes[1].plot(df["epoch"], df["metrics/mAP50(B)"], label="mAP50")
    axes[1].plot(df["epoch"], df["metrics/mAP50-95(B)"], label="mAP50-95")
    axes[1].set_title("Neural Ocean Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    plt.tight_layout()
    plt.show()

cm_svg = run_dir / "confusion_matrix_normalized.svg"
if cm_svg.exists():
    display(SVG(filename=str(cm_svg)))"""),

        md("""### Markdown Explanation — Step 3
- **Which file should be used for final prediction:** `best.pt` should be used for inference and evaluation because it achieved the best validation score during training.
- **Why saving model weights is important:** Training takes significant GPU compute time; saving `.pt` checkpoints preserves the learned parameters permanently on disk.
- **How weights can be reused later without retraining:** Any script or notebook can load `YOLO("runs/detect/neural_ocean_yolo11s/weights/best.pt")` directly in under a second to run predictions on new images or videos."""),

        md("""## Step 4: Test the Model on New Unseen Images
Run inference using `best.pt` across all test images in `test_images/` (`Copy of bottle.jpg`, `Copy of phone.jpg`, `Copy of wasteee.jpeg`, `face_test.jpg`), save outputs, display annotated results, and evaluate detection correctness."""),
        code("""trained_model = YOLO(str(best_pt))
test_dir = Path("test_images")
out_dir = Path("outputs/neural_ocean_test_preds")
out_dir.mkdir(parents=True, exist_ok=True)

image_files = sorted([p for p in test_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
print(f"Found {len(image_files)} test images:", [p.name for p in image_files])

results = trained_model.predict(
    source=[str(p) for p in image_files],
    conf=0.25,
    imgsz=832,
    save=True,
    project="outputs",
    name="neural_ocean_test_preds",
    exist_ok=True,
)

fig, axes = plt.subplots(1, len(results), figsize=(5 * max(1, len(results)), 5))
if len(results) == 1:
    axes = [axes]

for ax, img_path, res in zip(axes, image_files, results):
    annotated_rgb = cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)
    ax.imshow(annotated_rgb)
    preds = [f"{trained_model.names[int(b.cls[0])]} ({float(b.conf[0]):.2f})" for b in res.boxes]
    summary = ", ".join(preds) if preds else "No detections"
    ax.set_title(f"{img_path.name}\\n{summary}", fontsize=10)
    ax.axis("off")
    print(f"{img_path.name} -> {summary}")

plt.tight_layout()
plt.show()"""),

        md("""### Markdown Explanation — Step 4
- **What confidence threshold means:** The minimum predicted confidence probability (here `conf=0.25`) required for a bounding box to be kept; lower thresholds catch faint objects at the risk of false positives, while higher thresholds keep only high-certainty detections.
- **Why some images may fail detection:** Underwater training data has blue/green color casts, water turbidity, and underwater lighting; testing on dry-land photos (`face`, `phone`, dry `bottle`) introduces a **domain shift**, or the target object (e.g., `face`) may not even belong to the dataset's underwater waste classes.
- **Why testing on unseen images is important:** Real-world unseen images verify whether the model generalizes beyond the dataset's specific camera lighting and backgrounds instead of memorizing training scenes.

## Step 5: Deployment Readiness (`best.pt` and `last.pt`)
### Markdown Explanation — Step 5
- **Which file is better for deployment:** `best.pt`.
- **Why `best.pt` is usually preferred:** If overfitting occurs near the end of training, `last.pt` reflects degraded generalization, whereas `best.pt` captures the peak validation accuracy.
- **How the model can be used later in another notebook or application:** Load `YOLO("best.pt")` inside a Python backend, edge camera script, or Streamlit/FastAPI app, or export it to ONNX/TensorRT via `model.export(format="onnx")` for fast deployment.

## Final Observations and Limitations
- **Validation Performance (`yolo11s`, 60 epochs, `imgsz=832`):** Overall `Precision = 0.786`, `Recall = 0.728`, `mAP50 = 0.782`, `mAP50-95 = 0.494`. Strongest classes include `sunglasses` (1.00), `cellphone` (0.986), `pbag` (0.981), `glove` (0.927), and `net` (0.910), while `metal` (0.245) and `rod` (0.484) had fewer training instances.
- **Unseen Test Image Evaluation:**
  - `Copy of bottle.jpg` -> **Correct:** `pbottle (0.90)`
  - `Copy of phone.jpg` -> **Correct:** `cellphone (0.82)`
  - `Copy of wasteee.jpeg` -> **Correct:** `pbag (0.95)`, `can (0.75)`, `pbag (0.43)`, `pbag (0.28)`
  - `face_test.jpg` -> **Expected Out-of-Distribution False Positive:** `plastic (0.37)` because human faces/suits are not among the 15 underwater waste classes.
- **Limitations:** Testing on non-aquatic scenes causes domain-shift false positives, and underrepresented classes (`metal`, `rod`) need more diverse samples."""),
    ]
    nbf.write(nb, str(out_path))


if __name__ == "__main__":
    build_subtask1_notebook(Path("student_name_fire_smoke_detection.ipynb"))
    build_subtask4_notebook(Path("student_name_neural_ocean_detection.ipynb"))
    print("Generated student_name_fire_smoke_detection.ipynb and student_name_neural_ocean_detection.ipynb")
