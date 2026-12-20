import os
from pathlib import Path
root = Path(__file__).resolve().parents[2]
default = root/"data/raw"
if not (default/"images").exists() and (root.parent/"PetVision/data/raw/images").exists():
    default = root.parent/"PetVision/data/raw"
DATA_DIR = Path(os.getenv("PETVISION_DATA", default))
