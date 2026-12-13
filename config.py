"""Central configuration for the custom YOLO face recognition project."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_DIR / "assets"
YUNET_MODEL_PATH = ASSETS_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_DOWNLOAD_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

MY_FACES_DIR = PROJECT_DIR / "my_faces"
OTHER_FACES_DIR = PROJECT_DIR / "other_faces"
DATASET_DIR = PROJECT_DIR / "dataset"
MODELS_DIR = PROJECT_DIR / "models"
RUNS_DIR = PROJECT_DIR / "runs"

TRAINED_WEIGHTS_PATH = MODELS_DIR / "best.pt"
BASE_YOLO_MODEL = "yolo26n.pt"
RUN_NAME = "sudharsan_face"

PERSON_NAME = "Sudharsan"
CLASS_ID = 0

CONF_THRESHOLD = 0.65
YUNET_SCORE_THRESHOLD = 0.8
BOX_COLOR_BGR = (0, 255, 0)
TEXT_COLOR_BGR = (0, 0, 0)
BOX_THICKNESS = 2

DEFAULT_IMGSZ = 416
DEFAULT_EPOCHS = 50
DEFAULT_BATCH = 16
VAL_RATIO = 0.2
RANDOM_SEED = 42

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
