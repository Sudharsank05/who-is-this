# Who Is This?

A small computer vision project that learns to detect one target face and label it in a webcam feed, image, or video. When the model detects the trained face, it draws a green box and name label around it.

This project grew out of my computer vision learning journey. After studying the fundamentals, I built the project through hands-on **vibe coding**: using AI tools to help explore, implement, and refine the code while learning by running and inspecting the pipeline. It is a practical step from guided AI-assisted learning work in my [AIML-progress repository](https://github.com/Sudharsank05/AIML-progress) toward building and understanding a complete CV application.

## What it does

- Uses OpenCV YuNet to find face boxes in your training photos.
- Prepares and augments a YOLO dataset from your photos, with optional negative examples.
- Fine-tunes a pretrained Ultralytics YOLO model to detect the target face.
- Runs detection on a webcam, image, or video and draws a labeled box.
- Lets you adjust the displayed name and confidence threshold from the command line.

> This is a learning project and a single-target face detector, not a general face recognition system or an identity verification/security tool. Its accuracy depends on your training examples and conditions; test it carefully before relying on its output.

## How the pipeline works

```text
Your face photos ──> YuNet labels ──> Dataset and augmentations ──> Fine-tuned YOLO ──> Webcam / image / video detections
Optional non-target photos ─────────> Negative examples ──────────┘
```

The default label is `Sudharsan`. Add 8–20 clear photos of the target person, ideally with varied lighting and slight changes in angle. The preparation script uses the highest-confidence detected face in each image, so solo photos are recommended. Optionally add photos of other people or empty scenes to `other_faces/` as negative examples.

## Tech stack

- Python
- Ultralytics YOLO (`yolo26n.pt` base model)
- OpenCV and YuNet
- NumPy and PyYAML

## Project structure

```text
.
├── assets/                  # YuNet ONNX face detector
├── my_faces/                # Add your own target face photos here
├── other_faces/             # Optional negative examples
├── config.py                # Labels, paths, model and training settings
├── prepare_dataset.py       # Face labeling, augmentation and dataset creation
├── train.py                 # YOLO fine-tuning
├── recognize.py             # Webcam, image and video inference
└── requirements.txt         # Python dependencies
```

Generated datasets, model weights, and training runs are created locally and should not be committed. Check `.gitignore` before adding personal photos or generated files.

## Setup

Python 3.10+ is recommended. Create an environment and install the dependencies:

```bash
git clone https://github.com/Sudharsank05/who-is-this.git
cd who-is-this

python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The YuNet model is included under `assets/`. If it is missing, the dataset preparation script attempts to download it.

## Train your target-face model

1. Add 8–20 target-face photos to `my_faces/`.
2. Optionally add non-target people or background photos to `other_faces/`.
3. Prepare the dataset and train:

```bash
python prepare_dataset.py
python train.py
```

Training defaults to 50 epochs. The prepared dataset is written to `dataset/`, the training run to `runs/`, and the selected weights to `models/best.pt`.

To set a different label or adjust training:

```bash
python train.py --name "Alex" --epochs 50 --imgsz 416
```

## Run detection

Start the default webcam (press `q` to close the window):

```bash
python recognize.py
```

Use an image or video file instead:

```bash
python recognize.py --source path/to/photo.jpg
python recognize.py --source path/to/video.mp4
```

Save an annotated image, show the model confidence, or change the label:

```bash
python recognize.py --source path/to/photo.jpg --save output/annotated.jpg --show-conf
python recognize.py --name "Alex" --conf 0.7
```

The first run may download the pretrained YOLO weights. A webcam requires a working camera and a display window; image and video paths can be passed to `--source`.

## Try the pipeline without personal photos

Synthetic placeholder images can check that dataset preparation and training start correctly:

```bash
python prepare_dataset.py --placeholder
python train.py --placeholder --epochs 2 --imgsz 320
```

Placeholder training does not teach the model to detect a real person's face. Add real photos and retrain before using recognition mode.

## Tests

Run the project's test suite with:

```bash
python -m unittest discover -s tests -v
```

## Privacy

Training photos and generated model files stay on your machine when you run this project locally. Keep personal images and trained weights out of public commits unless you deliberately intend to share them. The initial setup may download model weights from their upstream sources.

## Learning and project context

This project follows my computer vision studies and complements my broader AI/ML notebooks in [AIML-progress](https://github.com/Sudharsank05/AIML-progress). The repository records an applied learning project: using AI-assisted, conversational coding as part of the build process, then running and reviewing the code to understand how the pieces fit together.
