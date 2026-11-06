"""Project-local paths and environment. Import before any ML library.

Mirrors env.sh so that running `python -m object_finder` without sourcing
env.sh still keeps every cache/weights dir inside the project folder.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
MODELS_DIR = PROJECT_ROOT / "models"
CACHE_DIR = PROJECT_ROOT / ".cache"
DATA_DIR = PROJECT_ROOT / "data"            # local camera imagery (gitignored)
RESULTS_CSV = REPO_ROOT / "results" / "benchmarks.csv"
ENV_FILE = PROJECT_ROOT / ".env"

_ENV = {
    "PIP_CACHE_DIR": CACHE_DIR / "pip",
    "HF_HOME": CACHE_DIR / "huggingface",
    "TORCH_HOME": CACHE_DIR / "torch",
    "XDG_CACHE_HOME": CACHE_DIR / "xdg",
    "MPLCONFIGDIR": CACHE_DIR / "matplotlib",
    "YOLO_CONFIG_DIR": CACHE_DIR / "ultralytics",
    "YOLO_OFFLINE": "1",
    "YOLO_AUTOINSTALL": "false",
    "OPENCV_LOG_LEVEL": "ERROR",
}


def setup_env() -> None:
    for k, v in _ENV.items():
        os.environ.setdefault(k, str(v))


setup_env()
