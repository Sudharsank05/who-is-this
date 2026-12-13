"""Unit and integration tests for the custom YOLO face recognition pipeline."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from prepare_dataset import (  # noqa: E402
    LabeledSample,
    augment_positive,
    create_face_detector,
    prepare_dataset,
    split_samples,
    xyxy_to_yolo,
)
from recognize import draw_face_box, load_trained_model  # noqa: E402


class TestDatasetPreparation(unittest.TestCase):
    def test_xyxy_to_yolo_normalizes_and_clamps(self) -> None:
        cx, cy, bw, bh = xyxy_to_yolo((50, 100, 150, 300), width=200, height=400)
        self.assertAlmostEqual(cx, 0.5)
        self.assertAlmostEqual(cy, 0.5)
        self.assertAlmostEqual(bw, 0.5)
        self.assertAlmostEqual(bh, 0.5)

        cx2, cy2, bw2, bh2 = xyxy_to_yolo((-10, -20, 250, 450), width=200, height=400)
        self.assertAlmostEqual(cx2, 0.5)
        self.assertAlmostEqual(cy2, 0.5)
        self.assertAlmostEqual(bw2, 1.0)
        self.assertAlmostEqual(bh2, 1.0)

    def test_augment_positive_preserves_flipped_bbox(self) -> None:
        img = np.zeros((200, 300, 3), dtype=np.uint8)
        sample = LabeledSample("test", img, (30, 40, 90, 120))
        variants = {v.stem: v for v in augment_positive(sample)}

        self.assertIn("test_flip", variants)
        self.assertEqual(variants["test_flip"].bbox, (210, 40, 270, 120))
        self.assertIn("test_zoomout", variants)
        zoom_img = variants["test_zoomout"].image
        self.assertGreater(zoom_img.shape[0], 200)
        self.assertGreater(zoom_img.shape[1], 300)

    def test_split_samples_separates_train_and_val(self) -> None:
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        samples = [LabeledSample(f"s{i}", img, (4, 4, 16, 16)) for i in range(5)]
        train, val = split_samples(samples, val_ratio=0.2, seed=42)

        self.assertEqual(len(train), 4)
        self.assertEqual(len(val), 1)
        self.assertTrue({s.stem for s in train}.isdisjoint({s.stem for s in val}))

        single_train, single_val = split_samples(samples[:1])
        self.assertEqual(len(single_train), 1)
        self.assertEqual(len(single_val), 1)

    def test_prepare_dataset_requires_images_without_placeholder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            my_faces = tmp_path / "my_faces"
            other_faces = tmp_path / "other_faces"
            dataset = tmp_path / "dataset"
            my_faces.mkdir()
            other_faces.mkdir()

            with self.assertRaises(FileNotFoundError):
                prepare_dataset(
                    my_faces_dir=my_faces,
                    other_faces_dir=other_faces,
                    dataset_dir=dataset,
                    use_placeholder=False,
                )

    def test_prepare_dataset_placeholder_creates_valid_yolo_structure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = tmp_path / "dataset"
            yaml_path = prepare_dataset(
                my_faces_dir=tmp_path / "my_faces",
                other_faces_dir=tmp_path / "other_faces",
                dataset_dir=dataset,
                person_name="Sudharsan",
                use_placeholder=True,
            )

            self.assertTrue(yaml_path.exists())
            parsed = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["names"][0], "Sudharsan")

            train_imgs = list((dataset / "images" / "train").glob("*.jpg"))
            val_imgs = list((dataset / "images" / "val").glob("*.jpg"))
            self.assertGreater(len(train_imgs), 0)
            self.assertGreater(len(val_imgs), 0)

            first_lbl = (dataset / "labels" / "val" / f"{val_imgs[0].stem}.txt").read_text(
                encoding="utf-8"
            )
            self.assertTrue(first_lbl.startswith("0 "))


class TestRecognitionHelpers(unittest.TestCase):
    def test_draw_face_box_draws_green_rectangle_and_top_edge_tag(self) -> None:
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        draw_face_box(frame, 20, 4, 100, 90, config.PERSON_NAME)
        # Green border pixel at top-left corner of box
        self.assertEqual(tuple(int(c) for c in frame[4, 20]), config.BOX_COLOR_BGR)

    def test_load_trained_model_missing_weights_message(self) -> None:
        with self.assertRaises(FileNotFoundError) as ctx:
            load_trained_model(Path("/nonexistent/best.pt"))
        self.assertIn("my_faces", str(ctx.exception))

    def test_bundled_yunet_model_loads_locally(self) -> None:
        self.assertTrue(config.YUNET_MODEL_PATH.exists())
        detector = create_face_detector(config.YUNET_MODEL_PATH)
        self.assertIsNotNone(detector)


if __name__ == "__main__":
    unittest.main()
