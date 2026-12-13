"""Real-time webcam and image face recognition using the fine-tuned YOLO model."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import config


def draw_face_box(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    label: str,
    color: tuple[int, int, int] = config.BOX_COLOR_BGR,
    thickness: int = config.BOX_THICKNESS,
) -> None:
    """Draw a green bounding box and a crisp label tag on the frame."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    text_thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)

    pad = 6
    tag_h = text_h + baseline + pad
    # Place tag above box when space allows, otherwise inside the top edge
    tag_top = y1 - tag_h if y1 - tag_h >= 0 else y1
    tag_bottom = tag_top + tag_h
    tag_right = min(frame.shape[1], x1 + text_w + pad * 2)

    cv2.rectangle(frame, (x1, tag_top), (tag_right, tag_bottom), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + pad, tag_bottom - baseline - pad // 2),
        font,
        font_scale,
        config.TEXT_COLOR_BGR,
        text_thickness,
        cv2.LINE_AA,
    )


def annotate_frame(
    frame: np.ndarray,
    model: YOLO,
    conf: float = config.CONF_THRESHOLD,
    person_name: str = config.PERSON_NAME,
    show_conf: bool = False,
) -> tuple[np.ndarray, int]:
    """Run YOLO prediction on a single frame and draw green boxes for target face detections."""
    annotated = frame.copy()
    results = model.predict(annotated, conf=conf, verbose=False)
    detections = 0

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        if cls_id != config.CLASS_ID:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        score = float(box.conf[0])
        label = f"{person_name} {score:.0%}" if show_conf else person_name
        draw_face_box(annotated, x1, y1, x2, y2, label)
        detections += 1

    return annotated, detections


def load_trained_model(weights_path: Path = config.TRAINED_WEIGHTS_PATH) -> YOLO:
    """Load the fine-tuned YOLO weights or explain how to train them first."""
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{weights_path}'.\n"
            "1. Drop 8-20 photos of your face into 'my_faces/'.\n"
            "2. Run 'python prepare_dataset.py' and 'python train.py'.\n"
            "Or run 'python train.py --placeholder' to test the pipeline first."
        )
    return YOLO(str(weights_path))


def run_recognition(
    source: str = "0",
    weights_path: Path = config.TRAINED_WEIGHTS_PATH,
    conf: float = config.CONF_THRESHOLD,
    person_name: str = config.PERSON_NAME,
    show_conf: bool = False,
    save_path: Path | None = None,
    no_show: bool = False,
) -> int:
    """Run face recognition on an image file, video file, or live webcam."""
    model = load_trained_model(weights_path)
    source_path = Path(source)

    if source_path.is_file() and source_path.suffix.lower() in config.IMAGE_EXTENSIONS:
        image = cv2.imread(str(source_path))
        if image is None:
            raise ValueError(f"Could not read image file: {source_path}")

        annotated, detections = annotate_frame(
            image, model, conf=conf, person_name=person_name, show_conf=show_conf
        )
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path), annotated)
            print(f"Saved annotated image to '{save_path}' ({detections} detection(s)).")

        if not no_show:
            cv2.imshow(f"Face Recognition - {person_name}", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return detections

    cap_source: int | str = int(source) if source.isdigit() else source
    camera = cv2.VideoCapture(cap_source)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    window_title = f"Face Recognition ({person_name}) - Press Q to Quit"
    total_detections = 0
    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                break

            annotated, detections = annotate_frame(
                frame, model, conf=conf, person_name=person_name, show_conf=show_conf
            )
            total_detections += detections

            if not no_show:
                cv2.imshow(window_title, annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        if not no_show:
            cv2.destroyAllWindows()

    return total_detections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect only your face with a green YOLO box.")
    parser.add_argument("--source", default="0", help="Webcam index (0) or path to image/video.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=config.TRAINED_WEIGHTS_PATH,
        help=f"Path to trained YOLO weights (default: {config.TRAINED_WEIGHTS_PATH}).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=config.CONF_THRESHOLD,
        help=f"Minimum confidence threshold (default: {config.CONF_THRESHOLD}).",
    )
    parser.add_argument(
        "--name",
        default=config.PERSON_NAME,
        help=f"Name displayed on the green box (default: {config.PERSON_NAME}).",
    )
    parser.add_argument("--show-conf", action="store_true", help="Show confidence % next to name.")
    parser.add_argument("--save", type=Path, default=None, help="Save output when source is an image.")
    parser.add_argument("--no-show", action="store_true", help="Run without opening a display window.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_recognition(
        source=args.source,
        weights_path=args.weights,
        conf=args.conf,
        person_name=args.name,
        show_conf=args.show_conf,
        save_path=args.save,
        no_show=args.no_show,
    )
