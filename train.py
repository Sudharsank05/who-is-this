"""Fine-tune a pretrained YOLO model to detect only your face."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

import config
from prepare_dataset import prepare_dataset


def train_face_model(
    data_yaml: Path | None = None,
    base_model: str = config.BASE_YOLO_MODEL,
    epochs: int = config.DEFAULT_EPOCHS,
    imgsz: int = config.DEFAULT_IMGSZ,
    batch: int = config.DEFAULT_BATCH,
    weights_out: Path = config.TRAINED_WEIGHTS_PATH,
    runs_dir: Path = config.RUNS_DIR,
    use_placeholder: bool = False,
    skip_prepare: bool = False,
    person_name: str = config.PERSON_NAME,
) -> Path:
    """Train YOLO on the prepared face dataset and export best.pt."""
    if data_yaml is None:
        data_yaml = config.DATASET_DIR / "data.yaml"

    if not skip_prepare or not data_yaml.exists():
        data_yaml = prepare_dataset(
            person_name=person_name,
            use_placeholder=use_placeholder,
        )

    local_base = config.PROJECT_DIR / base_model
    resolved_base = str(local_base) if local_base.exists() else base_model
    print(f"Starting YOLO fine-tuning with '{resolved_base}' on '{data_yaml}'...")
    model = YOLO(resolved_base)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(runs_dir),
        name=config.RUN_NAME,
        exist_ok=True,
        patience=20,
    )

    weights_dir = Path(results.save_dir) / "weights"
    best_pt = weights_dir / "best.pt"
    if not best_pt.exists():
        best_pt = weights_dir / "last.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Trained weights not found in {weights_dir}")

    weights_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, weights_out)
    print(f"Saved trained face model to '{weights_out}'.")
    print("Run 'python recognize.py' to start live webcam detection.")
    return weights_out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train custom YOLO face recognition model.")
    parser.add_argument("--base-model", default=config.BASE_YOLO_MODEL, help="Pretrained YOLO weights.")
    parser.add_argument("--epochs", type=int, default=config.DEFAULT_EPOCHS, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=config.DEFAULT_IMGSZ, help="Input image size.")
    parser.add_argument("--batch", type=int, default=config.DEFAULT_BATCH, help="Batch size.")
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Reuse existing dataset/data.yaml instead of regenerating it.",
    )
    parser.add_argument(
        "--placeholder",
        action="store_true",
        help="Train on synthetic placeholder data when real photos are not added yet.",
    )
    parser.add_argument(
        "--name",
        default=config.PERSON_NAME,
        help=f"Label name for class 0 (default: {config.PERSON_NAME}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_face_model(
        base_model=args.base_model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        skip_prepare=args.skip_prepare,
        use_placeholder=args.placeholder,
        person_name=args.name,
    )
