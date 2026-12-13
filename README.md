# My Face Recognition Project (`Sudharsan`)

Basic single-person face recognition built with **custom fine-tuned Ultralytics YOLO (`yolo26n.pt`)** and **OpenCV YuNet** auto-labeling. When your face is detected on the webcam, it draws a **green bounding box** labeled **`Sudharsan`**.

## Project Structure

- `config.py` — Central settings (`PERSON_NAME`, confidence threshold, model paths)
- `assets/face_detection_yunet_2023mar.onnx` — Pretrained YuNet detector used to auto-label your photos (auto-downloads if missing)
- `my_faces/` — Drop 8–20 solo photos of your face here
- `other_faces/` — *(Optional)* Drop photos of other people or empty backgrounds as negative samples to reduce false positives
- `prepare_dataset.py` — Auto-labels faces in `my_faces/` via YuNet, augments images safely, splits `train`/`val`, and writes `dataset/data.yaml`
- `train.py` — Fine-tunes `yolo26n.pt` and saves `models/best.pt`
- `recognize.py` — Runs live webcam (or static image/video) detection and draws the green box with `Sudharsan`
- `requirements.txt` — Python dependencies for standalone setup

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quickstart

### 1. Add your photos
Drop **8–20 clear photos of your face** (different lighting, slight angles, solo shots) into `my_faces/`.

*(Optional)* Drop photos of other people or empty scenes into `other_faces/` so the model learns not to trigger on anyone else.

### 2. Prepare the dataset & train YOLO
```bash
python prepare_dataset.py
python train.py
```

*(Tip: `train.py` automatically runs `prepare_dataset.py` if `dataset/data.yaml` doesn't exist yet, or if you pass `--prepare`.)*

### 3. Run webcam recognition
```bash
python recognize.py
```
Press **`q`** to close the webcam window.

To test on a static image instead of the webcam:
```bash
python recognize.py --source path/to/photo.jpg
```

### Testing Before Adding Your Photos (Placeholder Mode)
If you want to verify the pipeline before adding real photos:
```bash
python prepare_dataset.py --placeholder
python train.py --epochs 2 --imgsz 320 --skip-prepare
```
> **Note:** Placeholder mode trains on synthetic images and will **not** recognize your real face until you add your photos to `my_faces/` and re-run `prepare_dataset.py` + `train.py`.
