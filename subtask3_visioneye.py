"""Subtask 3: VisionEye Object Mapping Using YOLO11 and Ultralytics Solutions."""

from pathlib import Path
import cv2
from ultralytics import solutions


def run_visioneye_mapping(
    video_path: str = "videos/traffic_demo.mp4",
    output_path: str = "outputs/visioneye_output.mp4",
    model_path: str = "yolo11n.pt",
    classes: list[int] | None = None,
) -> dict:
    """Map detected objects from a fixed visual focal point using VisionEye."""
    if classes is None:
        # Filter to selected COCO classes: 0=person, 2=car
        classes = [0, 2]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    assert cap.isOpened(), f"Error: Could not open video file: {video_path}"

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Observer focal point placed near bottom-center of frame
    vision_point = (w // 2, h - 50)

    video_writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )
    assert video_writer.isOpened(), f"Error: Could not create output video: {output_path}"

    visioneye = solutions.VisionEye(
        show=False,
        model=model_path,
        classes=classes,
        vision_point=vision_point,
        line_width=3,
        verbose=False,
    )

    frame_idx = 0
    max_tracks = 0
    preview_saved = False

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        results = visioneye.process(frame)
        annotated = results.plot_im
        video_writer.write(annotated)

        max_tracks = max(max_tracks, results.total_tracks)
        frame_idx += 1

        if not preview_saved and frame_idx >= min(60, max(1, total_frames // 3)):
            cv2.imwrite("outputs/visioneye_preview.jpg", annotated)
            preview_saved = True

    cap.release()
    video_writer.release()

    return {
        "video_path": video_path,
        "output_path": output_path,
        "resolution": (w, h),
        "fps": fps,
        "frames_processed": frame_idx,
        "selected_classes": classes,
        "vision_point": vision_point,
        "max_concurrent_tracks": max_tracks,
    }


if __name__ == "__main__":
    result = run_visioneye_mapping()
    print("VisionEye Mapping Summary:")
    for k, v in result.items():
        print(f"  {k}: {v}")
