import os
from pathlib import Path

DATA_DIR = Path(os.getenv("PETVISION_DATA", Path(__file__).resolve().parents[1] / "data/raw"))
