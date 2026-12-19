"""Subtask 2: Object Counting in Video Using YOLO11 and Ultralytics ObjectCounter."""

from pathlib import Path
import cv2
import numpy as np
from ultralytics import solutions


def run_object_counting(
    video_path: str = "videos/vehicles.mp4",
    output_path: str = "outputs/object_counting_output.mp4",
    model_path: str = "yolo11n.pt",
    classes: list[int] | None = None,
) -> dict:
    """Count vehicles crossing a defined horizontal line in a traffic video."""
    if classes is None:
        # COCO classes: 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
        classes = [0, 1, 2, 3, 5, 7]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    assert cap.isOpened(), f"Error: Could not open video file: {video_path}"

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Define counting line across the highway (Point 1 -> Point 2)
    line_points = [(0, int(h * 0.60)), (w, int(h * 0.60))]

    video_writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )
    assert video_writer.isOpened(), f"Error: Could not create output video: {output_path}"

    counter = solutions.ObjectCounter(
        show=False,
        region=line_points,
        model=model_path,
        classes=classes,
        line_width=4,
        verbose=False,
    )

    frame_idx = 0
    preview_saved = False
    last_results = None

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        last_results = counter.process(frame)
        annotated = last_results.plot_im.copy()
        for track_id in counter.track_ids:
            track = counter.track_history.get(track_id, [])
            if len(track) > 1:
                pts = np.array(track, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated, [pts], isClosed=False, color=(0, 255, 255), thickness=3)
        video_writer.write(annotated)

        frame_idx += 1
        # Save a mid-video preview frame once objects have crossed for visual verification
        if not preview_saved and frame_idx >= min(250, max(1, total_frames // 2)):
            cv2.imwrite("outputs/object_counting_preview.jpg", annotated)
            preview_saved = True

    cap.release()
    video_writer.release()

    summary = {
        "video_path": video_path,
        "output_path": output_path,
        "resolution": (w, h),
        "fps": fps,
        "frames_processed": frame_idx,
        "line_points": line_points,
        "in_count": last_results.in_count if last_results else 0,
        "out_count": last_results.out_count if last_results else 0,
        "classwise_count": last_results.classwise_count if last_results else {},
    }
    return summary


if __name__ == "__main__":
    result = run_object_counting()
    print("Object Counting Summary:")
    for k, v in result.items():
        print(f"  {k}: {v}")
