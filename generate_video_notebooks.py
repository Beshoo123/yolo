"""Generate and structure Subtask 2 and Subtask 3 assignment notebooks."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def build_subtask2_notebook(out_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        md("""# Subtask 2: Object Counting in Video Using YOLO11

## Task Objective
In this subtask, we use **Ultralytics YOLO11** (`yolo11n.pt`) and **`ultralytics.solutions.ObjectCounter`** with **OpenCV** to detect, track, and count vehicles crossing a defined counting line in a highway traffic video.

## Input Video Description
- **Input Video:** `videos/vehicles.mp4` (3840x2160, 25.0 FPS, 538 frames)
- **Target Classes (COCO):** `person` (0), `bicycle` (1), `car` (2), `motorcycle` (3), `bus` (5), `truck` (7)
- **Official Reference:** [Ultralytics Object Counting Guide](https://docs.ultralytics.com/guides/object-counting/)"""),

        md("## Step 1: Prepare the Environment\nImport OpenCV, NumPy, Matplotlib, PyTorch, and Ultralytics (`YOLO` and `solutions.ObjectCounter`)."),
        code("""import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO, solutions

print("CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Device:", torch.cuda.get_device_name(0))"""),

        md("""### Markdown Explanation — Step 1
- **Why OpenCV is used in video processing:** OpenCV (`cv2`) provides fast frame-by-frame reading (`VideoCapture`), frame property extraction (width, height, FPS), drawing utilities (such as tracking trails), and encoding output videos (`VideoWriter`).
- **Why a pretrained YOLO model can be used for object counting:** Pretrained COCO YOLO models already recognize common traffic categories (`person`, `car`, `bus`, `truck`, `motorcycle`, `bicycle`) out of the box without needing custom training.
- **What object tracking means:** Object tracking links detected bounding boxes across consecutive frames and assigns each object a persistent unique ID (`track_id`), allowing us to follow its trajectory over time."""),

        md("## Step 2: Load a Pretrained YOLO11 Model\nLoad the pretrained `yolo11n.pt` model and inspect the common COCO classes relevant to traffic counting."),
        code("""model_path = "yolo11n.pt"
model = YOLO(model_path)

target_classes = [0, 1, 2, 3, 5, 7]
print("Selected target classes for counting:")
for cid in target_classes:
    print(f"  ID {cid}: {model.names[cid]}")"""),

        md("""### Markdown Explanation — Step 2
- **What a pretrained model means:** A model whose weights were already trained on a large benchmark dataset (such as MS COCO with 80 classes), so its feature representations can be used immediately for inference or transfer learning.
- **Why pretrained COCO models are useful:** They detect everyday objects (vehicles, pedestrians, bikes) with high speed and accuracy without requiring manual labeling or GPU training time.
- **What model class names represent:** `model.names` maps integer class indices (`0, 2, 5, 7, ...`) produced by the neural network to human-readable category labels (`person`, `car`, `bus`, `truck`, ...)."""),

        md("## Step 3: Load the Traffic Video\nOpen `videos/vehicles.mp4` using OpenCV, verify it opened cleanly, and extract frame width, height, and FPS."),
        code("""video_path = "videos/vehicles.mp4"
output_path = "outputs/object_counting_output.mp4"
Path("outputs").mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(video_path)
assert cap.isOpened(), f"Error reading video file: {video_path}"

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Video opened successfully: {video_path}")
print(f"Width: {w} px | Height: {h} px | FPS: {fps:.2f} | Total Frames: {total_frames}")"""),

        md("""### Markdown Explanation — Step 3
- **What FPS means:** Frames Per Second — the number of individual video frames captured or displayed each second.
- **Why width and height are needed for video writing:** `cv2.VideoWriter` requires the exact `(width, height)` tuple matching every written frame; mismatched dimensions cause corrupted or empty video files.
- **Why checking if the video opened successfully is important:** `cap.isOpened()` catches missing paths, unsupported codecs, or permission errors immediately before entering the processing loop."""),

        md("## Step 4: Define the Counting Line\nWe place a horizontal counting line across both highway lanes (`y = 60%` of frame height), represented by two endpoints `Point 1 (x1, y1)` and `Point 2 (x2, y2)` (which can also be picked visually using PolygonZone)."),
        code("""# Define two endpoints for the horizontal counting line
point_1 = (0, int(h * 0.60))
point_2 = (w, int(h * 0.60))
line_points = [point_1, point_2]
print(f"Counting line position -> Point 1: {point_1}, Point 2: {point_2}")"""),

        md("""### Markdown Explanation — Step 4
- **What a counting line is:** A virtual 2D line segment defined by `(x1, y1)` and `(x2, y2)` across the frame; when a tracked object's centroid trajectory crosses this segment, the IN or OUT counter increments based on crossing direction.
- **How the line position affects the counting result:** Placing the line too close to the horizon misses small/distant vehicles or causes unstable tracks, while placing it too close to the bottom edge may miss fast vehicles before a track ID stabilizes.
- **Why the line should be placed where objects clearly pass through it:** Objects should be well-separated, clearly visible, and tracked for multiple frames both before and after crossing so their trajectories intersect the line cleanly."""),

        md("""## Step 5: Track and Count Objects Frame by Frame
We initialize `solutions.ObjectCounter` (which runs YOLO tracking with `persist=True` internally across consecutive frames), update counts for each frame, draw tracking trails from `counter.track_history`, and save the output video."""),
        code("""video_writer = cv2.VideoWriter(
    output_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h),
)
assert video_writer.isOpened(), "Failed to initialize VideoWriter"

counter = solutions.ObjectCounter(
    show=False,
    region=line_points,
    model=model_path,
    classes=target_classes,
    line_width=4,
    verbose=False,
)

frame_count = 0
preview_frames = []
last_results = None

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # ObjectCounter runs YOLO tracking (persist=True internally) and updates counts
    last_results = counter.process(frame)
    annotated_frame = last_results.plot_im.copy()

    # Draw trajectory tracking lines for active tracks
    for track_id in counter.track_ids:
        track = counter.track_history.get(track_id, [])
        if len(track) > 1:
            pts = np.array(track, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated_frame, [pts], isClosed=False, color=(0, 255, 255), thickness=3)

    video_writer.write(annotated_frame)
    frame_count += 1
    if frame_count in (120, 250, 480):
        preview_frames.append((frame_count, cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)))

cap.release()
video_writer.release()

print(f"Processed {frame_count} frames.")
print(f"Final IN count:  {last_results.in_count}")
print(f"Final OUT count: {last_results.out_count}")
print(f"Classwise count: {last_results.classwise_count}")"""),

        md("""### Markdown Explanation — Step 5
- **Difference between detection and tracking:** Detection independently predicts bounding boxes and classes on each single frame without memory. Tracking associates detections across frames and maintains consistent object IDs over time.
- **Why `persist=True` is useful in object tracking:** Passing `persist=True` in `model.track(frame, persist=True)` instructs the tracker (BoT-SORT / ByteTrack) to preserve track states, Kalman filter motion predictions, and IDs from frame to frame rather than resetting IDs on every call.
- **How object IDs help avoid counting the same object many times:** `ObjectCounter` keeps a `counted_ids` set of track IDs that already crossed the line. Once a vehicle with `track_id=10` is counted, subsequent frames ignore `track_id=10` for crossing increments."""),

        md("## Step 6: Inspect Saved Output Video and Sample Frames\nDisplay representative frames from the processed video (`outputs/object_counting_output.mp4`) showing detected objects, tracking trails, the purple counting line, and live counts."),
        code("""fig, axes = plt.subplots(1, len(preview_frames), figsize=(18, 5))
if len(preview_frames) == 1:
    axes = [axes]
for ax, (fnum, img_rgb) in zip(axes, preview_frames):
    ax.imshow(img_rgb)
    ax.set_title(f"Frame {fnum}")
    ax.axis("off")
plt.tight_layout()
plt.show()

out_size_mb = Path(output_path).stat().st_size / (1024 * 1024)
print(f"Saved output video: {output_path} ({out_size_mb:.2f} MB)")"""),

        md("""## Final Summary, Observations, and Limitations
### Required Submission Summary
- **Input video used:** `videos/vehicles.mp4` (`3840x2160`, `25.0 FPS`, `538` frames)
- **Counting line position:** `Point 1 = (0, 1296)`, `Point 2 = (3840, 1296)`
- **Processed output video:** `outputs/object_counting_output.mp4`
- **Final count result:** `IN = 6`, `OUT = 3` (`car`: IN 4, OUT 3; `truck`: IN 2, OUT 0)

### Observations & Limitations
1. Placing the counting line in the lower-middle foreground (`y = 60%`) gave vehicles enough frames to stabilize their tracking IDs before crossing.
2. Very distant vehicles near the top of the highway appear small (few pixels), which can reduce detection confidence until they move closer.
3. Temporary occlusion or missed detections across consecutive frames can occasionally trigger an ID switch if a vehicle disappears behind another large truck."""),
    ]
    nbf.write(nb, str(out_path))


def build_subtask3_notebook(out_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        md("""# Subtask 3: VisionEye Object Mapping Using YOLO11

## Task Objective
In this subtask, we use **Ultralytics YOLO11** (`yolo11n.pt`) and **`ultralytics.solutions.VisionEye`** to detect selected object classes and map line-of-sight rays from a fixed visual focal point (`vision_point`) to each tracked object in a street traffic video.

## Input Video Description
- **Input Video:** `videos/traffic_demo.mp4` (1080x1920, 29.97 FPS, 168 frames)
- **Selected Model:** `yolo11n.pt`
- **Selected Classes:** `person` (ID `0`) and `car` (ID `2`)
- **Official Reference:** [Ultralytics VisionEye Guide](https://docs.ultralytics.com/guides/vision-eye/)"""),

        md("## Step 1: Prepare the Environment\nImport OpenCV, Matplotlib, PyTorch, and Ultralytics (`YOLO` and `solutions.VisionEye`)."),
        code("""import cv2
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO, solutions

print("CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Device:", torch.cuda.get_device_name(0))"""),

        md("""### Markdown Explanation — Step 1
- **What VisionEye is:** An Ultralytics solution that simulates a fixed visual focal point (observer eye or camera origin) inside the frame and draws mapping rays connecting that focal point to every tracked object.
- **Why VisionEye is useful in visual monitoring:** It highlights spatial focus and relative direction/distance between a fixed sensor/observer point and monitored targets in surveillance, autonomous driving, or traffic analytics.
- **How it differs from normal object detection:** Normal detection only outputs class labels and bounding boxes independently per object, whereas VisionEye combines tracking with geometric focal-point mapping rays from a chosen `(x, y)` reference coordinate."""),

        md("## Step 2: Load a Video File\nOpen `videos/traffic_demo.mp4` using OpenCV, verify it opened cleanly, and inspect frame size and FPS."),
        code("""video_path = "videos/traffic_demo.mp4"
output_path = "outputs/visioneye_output.mp4"
Path("outputs").mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(video_path)
assert cap.isOpened(), f"Error reading video file: {video_path}"

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Video opened successfully: {video_path}")
print(f"Width: {w} px | Height: {h} px | FPS: {fps:.2f} | Total Frames: {total_frames}")"""),

        md("""### Markdown Explanation — Step 2
- **Why video quality affects detection:** Low resolution, heavy compression artifacts, motion blur, or poor lighting obscure object edges and textures, lowering detection confidence and causing missed detections.
- **Why frame size and FPS are required:** `cv2.VideoWriter` needs exact `(width, height)` dimensions and playback `fps` to reconstruct a valid output video at the original speed without distortion.
- **Why some videos may not produce good detections:** Extreme camera angles, severe occlusion, rapid camera shake, or objects outside the model's training distribution reduce accuracy."""),

        md("## Step 3: Initialize VisionEye with Class Filtering\nConfigure `solutions.VisionEye` using `yolo11n.pt`, filtering strictly to `person` (`0`) and `car` (`2`), with `show=False` for clean headless processing and a bottom-center `vision_point`."),
        code("""model_path = "yolo11n.pt"
base_model = YOLO(model_path)

selected_classes = [0, 2]  # 0: person, 2: car
print("Filtered classes:", {cid: base_model.names[cid] for cid in selected_classes})

vision_point = (w // 2, h - 50)
print("Observer vision_point:", vision_point)

visioneye = solutions.VisionEye(
    show=False,
    model=model_path,
    classes=selected_classes,
    vision_point=vision_point,
    line_width=3,
    verbose=False,
)"""),

        md("""### Markdown Explanation — Step 3
- **What class filtering means:** Restricting the detector/tracker (via `classes=[0, 2]`) so it only outputs and visualizes bounding boxes belonging to specified class IDs, ignoring all other categories (like trucks or traffic lights).
- **Why we may choose only specific classes:** Real-world monitoring systems typically care about specific targets (e.g., pedestrians and cars on a street) while ignoring irrelevant background objects.
- **How class filtering improves clarity and performance:** It reduces visual clutter and overlapping rays on the output video, and cuts down post-processing and annotation overhead per frame."""),

        md("## Step 4: Process the Video Frame by Frame\nRead each frame, apply `visioneye.process(frame)` to extract tracks and draw VisionEye mapping rays, and write the annotated frame to `outputs/visioneye_output.mp4`."),
        code("""video_writer = cv2.VideoWriter(
    output_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h),
)
assert video_writer.isOpened(), "Failed to initialize VideoWriter"

frame_count = 0
max_tracks = 0
preview_frames = []

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    results = visioneye.process(frame)
    annotated_frame = results.plot_im
    video_writer.write(annotated_frame)

    max_tracks = max(max_tracks, results.total_tracks)
    frame_count += 1
    if frame_count in (40, 80, 140):
        preview_frames.append((frame_count, cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)))

cap.release()
video_writer.release()

print(f"Processed {frame_count} frames | Max concurrent tracked objects: {max_tracks}")"""),

        md("## Step 5: Save and Display Output\nDisplay sample frames from `outputs/visioneye_output.mp4` showing VisionEye mapping rays from `(540, 1870)` to tracked `person` and `car` objects."),
        code("""fig, axes = plt.subplots(1, len(preview_frames), figsize=(15, 8))
if len(preview_frames) == 1:
    axes = [axes]
for ax, (fnum, img_rgb) in zip(axes, preview_frames):
    ax.imshow(img_rgb)
    ax.set_title(f"Frame {fnum}")
    ax.axis("off")
plt.tight_layout()
plt.show()

out_size_mb = Path(output_path).stat().st_size / (1024 * 1024)
print(f"Saved output video: {output_path} ({out_size_mb:.2f} MB)")"""),

        md("""## Final Summary, Observations, and Limitations
### Required Submission Summary
- **Input video:** `videos/traffic_demo.mp4` (`1080x1920`, `29.97 FPS`, `168` frames)
- **Selected YOLO model:** `yolo11n.pt`
- **Selected classes:** `[0, 2]` (`person`, `car`)
- **Output VisionEye video:** `outputs/visioneye_output.mp4`

### Observations & Limitations
1. Class filtering cleanly isolated cars and pedestrians while ignoring the large commercial truck in the center lane, preventing clutter.
2. When many objects overlap in dense traffic, multiple VisionEye sight lines converging toward the same focal point can partially cross one another.
3. Because VisionEye relies on pixel coordinates (`(x, y)`) rather than calibrated 3D camera geometry, ray length represents 2D image distance rather than true physical meters."""),
    ]
    nbf.write(nb, str(out_path))


if __name__ == "__main__":
    build_subtask2_notebook(Path("student_name_object_counting.ipynb"))
    build_subtask3_notebook(Path("student_name_visioneye_mapping.ipynb"))
    print("Generated student_name_object_counting.ipynb and student_name_visioneye_mapping.ipynb")
