from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"

F1_MODEL = MODELS_DIR / "f1_detector.pt"
CONFIDENCE_THRESHOLD = 0.25

TEAM_CLASSES = [
    "Alfa-Romeo", "Alpha-Tauri", "Alpine", "Aston-Martin", "Ferrari",
    "Haas", "Mclaren", "Mercedes", "Red-Bull-Racing", "Williams",
]

OUTPUTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
