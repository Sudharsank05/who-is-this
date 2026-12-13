"""Prepare and augment a single-class YOLO face dataset from raw user photos."""

from __future__ import annotations

import argparse
import random
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

import config


@dataclass(frozen=True)
class LabeledSample:
    """An image paired with a pixel-space bounding box (x1, y1, x2, y2)."""

    stem: str
    image: np.ndarray
    bbox: tuple[int, int, int, int] | None  # None indicates a negative (background) sample


def list_images(directory: Path) -> list[Path]:
    """Return sorted image file paths inside a directory."""
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS
    )


def ensure_yunet_model(model_path: Path = config.YUNET_MODEL_PATH) -> Path:
    """Ensure the YuNet ONNX model exists locally, downloading it if missing."""
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading YuNet face detector to '{model_path}'...")
    urllib.request.urlretrieve(config.YUNET_DOWNLOAD_URL, model_path)
    return model_path


def create_face_detector(
    model_path: Path = config.YUNET_MODEL_PATH,
    score_threshold: float = config.YUNET_SCORE_THRESHOLD,
) -> cv2.FaceDetectorYN:
    """Load the OpenCV YuNet face detector."""
    resolved_path = ensure_yunet_model(model_path)
    return cv2.FaceDetectorYN.create(
        model=str(resolved_path),
        config="",
        input_size=(320, 320),
        score_threshold=score_threshold,
        nms_threshold=0.3,
        top_k=100,
    )


def detect_primary_face(
    detector: cv2.FaceDetectorYN,
    image: np.ndarray,
    image_name: str = "",
) -> tuple[int, int, int, int] | None:
    """Detect the highest-confidence face in an image and return clamped (x1, y1, x2, y2)."""
    height, width = image.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)

    if faces is None or len(faces) == 0:
        print(f"[WARN] No face detected in '{image_name}' — skipping.")
        return None

    if len(faces) > 1:
        print(
            f"[WARN] Detected {len(faces)} faces in '{image_name}'. "
            "Using highest-confidence face; solo photos are recommended."
        )

    best_idx = int(np.argmax(faces[:, 14]))
    x, y, w, h = faces[best_idx][:4]
    x1 = max(0, int(round(x)))
    y1 = max(0, int(round(y)))
    x2 = min(width, int(round(x + w)))
    y2 = min(height, int(round(y + h)))

    if x2 <= x1 or y2 <= y1:
        print(f"[WARN] Degenerate bounding box in '{image_name}' — skipping.")
        return None
    return (x1, y1, x2, y2)


def xyxy_to_yolo(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Convert pixel (x1, y1, x2, y2) to normalized clamped YOLO (cx, cy, bw, bh)."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {width}x{height}.")

    x1, y1, x2, y2 = bbox
    x1 = max(0.0, min(float(width), float(x1)))
    x2 = max(0.0, min(float(width), float(x2)))
    y1 = max(0.0, min(float(height), float(y1)))
    y2 = max(0.0, min(float(height), float(y2)))

    bw = max(0.0, (x2 - x1) / width)
    bh = max(0.0, (y2 - y1) / height)
    cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / width))
    cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / height))
    return (cx, cy, bw, bh)


def augment_positive(sample: LabeledSample) -> list[LabeledSample]:
    """Generate label-preserving augmented variants for a positive face sample."""
    assert sample.bbox is not None
    img = sample.image
    h, w = img.shape[:2]
    x1, y1, x2, y2 = sample.bbox

    variants = [
        LabeledSample(f"{sample.stem}_orig", img, (x1, y1, x2, y2)),
        LabeledSample(
            f"{sample.stem}_flip",
            cv2.flip(img, 1),
            (w - x2, y1, w - x1, y2),
        ),
        LabeledSample(
            f"{sample.stem}_bright",
            cv2.convertScaleAbs(img, alpha=1.15, beta=18),
            (x1, y1, x2, y2),
        ),
        LabeledSample(
            f"{sample.stem}_dark",
            cv2.convertScaleAbs(img, alpha=0.85, beta=-18),
            (x1, y1, x2, y2),
        ),
        LabeledSample(
            f"{sample.stem}_contrast",
            cv2.convertScaleAbs(img, alpha=1.25, beta=-10),
            (x1, y1, x2, y2),
        ),
        LabeledSample(
            f"{sample.stem}_blur",
            cv2.GaussianBlur(img, (5, 5), 0),
            (x1, y1, x2, y2),
        ),
    ]

    # Zoom-out padding teaches YOLO to detect your face at farther webcam distances
    pad_x = max(8, int(round(w * 0.12)))
    pad_y = max(8, int(round(h * 0.12)))
    padded = cv2.copyMakeBorder(img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REFLECT_101)
    variants.append(
        LabeledSample(
            f"{sample.stem}_zoomout",
            padded,
            (x1 + pad_x, y1 + pad_y, x2 + pad_x, y2 + pad_y),
        )
    )

    # Tighter crop keeping at least 10% margin around the face bounding box
    margin_x = max(0, min(x1 // 2, (w - x2) // 2))
    margin_y = max(0, min(y1 // 2, (h - y2) // 2))
    if margin_x >= 4 and margin_y >= 4:
        cropped = img[margin_y : h - margin_y, margin_x : w - margin_x]
        variants.append(
            LabeledSample(
                f"{sample.stem}_crop",
                cropped,
                (x1 - margin_x, y1 - margin_y, x2 - margin_x, y2 - margin_y),
            )
        )

    return variants


def augment_negative(sample: LabeledSample) -> list[LabeledSample]:
    """Generate basic variants for a negative (non-target) sample."""
    img = sample.image
    return [
        LabeledSample(f"{sample.stem}_orig", img, None),
        LabeledSample(f"{sample.stem}_flip", cv2.flip(img, 1), None),
    ]


def split_samples(
    samples: list[LabeledSample],
    val_ratio: float = config.VAL_RATIO,
    seed: int = config.RANDOM_SEED,
) -> tuple[list[LabeledSample], list[LabeledSample]]:
    """Split source samples into (train, val) before augmentation to avoid leakage."""
    if not samples:
        return [], []
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) == 1:
        return shuffled, shuffled

    val_count = max(1, min(len(shuffled) - 1, round(len(shuffled) * val_ratio)))
    return shuffled[val_count:], shuffled[:val_count]


def generate_placeholder_samples(count: int = 6) -> list[LabeledSample]:
    """Create synthetic placeholder images with known bounding boxes for pipeline testing."""
    samples: list[LabeledSample] = []
    size = 416
    rng = random.Random(config.RANDOM_SEED)

    for idx in range(count):
        bg_val = 40 + idx * 25
        img = np.full((size, size, 3), (bg_val, bg_val + 15, bg_val + 30), dtype=np.uint8)

        cx = rng.randint(130, size - 130)
        cy = rng.randint(130, size - 130)
        rx = rng.randint(55, 80)
        ry = int(rx * 1.2)

        # Draw a simple synthetic face-like pattern so YOLO can learn a clear visual target
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (185, 205, 230), -1)
        eye_dx = rx // 3
        eye_y = cy - ry // 5
        cv2.circle(img, (cx - eye_dx, eye_y), max(5, rx // 9), (40, 40, 40), -1)
        cv2.circle(img, (cx + eye_dx, eye_y), max(5, rx // 9), (40, 40, 40), -1)
        cv2.ellipse(img, (cx, cy + ry // 3), (rx // 3, ry // 8), 0, 0, 180, (90, 90, 180), 3)

        bbox = (cx - rx, cy - ry, cx + rx, cy + ry)
        samples.append(LabeledSample(f"placeholder_{idx}", img, bbox))

    return samples


def write_split(samples: list[LabeledSample], images_dir: Path, labels_dir: Path) -> int:
    """Write images and YOLO .txt label files to a split directory."""
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for sample in samples:
        img_path = images_dir / f"{sample.stem}.jpg"
        lbl_path = labels_dir / f"{sample.stem}.txt"

        if not cv2.imwrite(str(img_path), sample.image):
            raise RuntimeError(f"Failed to write image: {img_path}")

        if sample.bbox is None:
            lbl_path.write_text("", encoding="utf-8")
        else:
            h, w = sample.image.shape[:2]
            cx, cy, bw, bh = xyxy_to_yolo(sample.bbox, w, h)
            lbl_path.write_text(
                f"{config.CLASS_ID} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n",
                encoding="utf-8",
            )
        written += 1

    return written


def write_data_yaml(dataset_dir: Path, person_name: str = config.PERSON_NAME) -> Path:
    """Write Ultralytics dataset YAML configuration."""
    yaml_path = dataset_dir / "data.yaml"
    payload = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {config.CLASS_ID: person_name},
    }
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return yaml_path


def prepare_dataset(
    my_faces_dir: Path = config.MY_FACES_DIR,
    other_faces_dir: Path = config.OTHER_FACES_DIR,
    dataset_dir: Path = config.DATASET_DIR,
    yunet_model_path: Path = config.YUNET_MODEL_PATH,
    person_name: str = config.PERSON_NAME,
    use_placeholder: bool = False,
) -> Path:
    """Build the YOLO train/val dataset and return the path to data.yaml."""
    my_face_paths = list_images(my_faces_dir)

    if use_placeholder:
        print(
            "[WARNING] Generating synthetic placeholder dataset. "
            f"Add real photos to '{my_faces_dir}' and re-run before real webcam use!"
        )
        positives = generate_placeholder_samples()
    elif not my_face_paths:
        raise FileNotFoundError(
            f"No images found in '{my_faces_dir}'. "
            "Drop 8-20 photos of your face there and re-run, "
            "or run with '--placeholder' to test the pipeline first."
        )
    else:
        detector = create_face_detector(yunet_model_path)
        positives = []
        for img_path in my_face_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[WARN] Could not read '{img_path.name}' — skipping.")
                continue
            bbox = detect_primary_face(detector, img, img_path.name)
            if bbox is not None:
                positives.append(LabeledSample(f"pos_{img_path.stem}", img, bbox))

        if not positives:
            raise RuntimeError(
                f"No detectable faces found in '{my_faces_dir}'. "
                "Ensure photos clearly show your face."
            )

        if len(positives) < 3:
            print(
                f"[WARN] Only {len(positives)} usable face photo(s) found. "
                "Adding 8-20 varied photos improves accuracy significantly."
            )

    negatives: list[LabeledSample] = []
    if not use_placeholder:
        for img_path in list_images(other_faces_dir):
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[WARN] Could not read negative image '{img_path.name}' — skipping.")
                continue
            negatives.append(LabeledSample(f"neg_{img_path.stem}", img, None))

    pos_train_raw, pos_val_raw = split_samples(positives)
    neg_train_raw, neg_val_raw = split_samples(negatives)

    train_samples: list[LabeledSample] = []
    for s in pos_train_raw:
        train_samples.extend(augment_positive(s))
    for s in neg_train_raw:
        train_samples.extend(augment_negative(s))

    # Keep validation clean (original unaugmented images, or full set if only 1 raw photo)
    val_samples = list(pos_val_raw) + list(neg_val_raw)

    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    train_count = write_split(
        train_samples,
        dataset_dir / "images" / "train",
        dataset_dir / "labels" / "train",
    )
    val_count = write_split(
        val_samples,
        dataset_dir / "images" / "val",
        dataset_dir / "labels" / "val",
    )
    yaml_path = write_data_yaml(dataset_dir, person_name=person_name)

    print(
        f"Dataset ready at '{dataset_dir}': "
        f"{train_count} train image(s), {val_count} val image(s) "
        f"(class 0: '{person_name}')."
    )
    return yaml_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare YOLO dataset for face recognition.")
    parser.add_argument(
        "--placeholder",
        action="store_true",
        help="Generate synthetic placeholder images to test the pipeline without real photos.",
    )
    parser.add_argument(
        "--name",
        default=config.PERSON_NAME,
        help=f"Label name for class 0 (default: {config.PERSON_NAME}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_dataset(person_name=args.name, use_placeholder=args.placeholder)
