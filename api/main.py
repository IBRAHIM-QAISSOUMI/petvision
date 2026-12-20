import sys
import json
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Keep the module path recorded in the trained joblib artifact.
sys.path.insert(0, str(ROOT / "model"))
if (ROOT / ".deps").exists():
    sys.path.insert(0, str(ROOT / ".deps"))

import cv2
import joblib
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from src.paths import DATA_DIR

app = FastAPI(title="PetVision")
bundle = joblib.load(ROOT / "model/models/petvision.joblib")
metrics = json.loads((ROOT / "model/outputs/metrics.json").read_text())
examples = ["Bengal_201.jpg", "beagle_199.jpg", "Ragdoll_228.jpg", "samoyed_194.jpg"]


@app.get("/api/info")
def info():
    available = [i for i, name in enumerate(examples) if (DATA_DIR/"images"/name).is_file()]
    return {"examples": available, "metrics": metrics["test"], "size": metrics["test_size"]}


@app.get("/api/example/{index}")
def example(index: int):
    if index not in info()["examples"]:
        raise HTTPException(404)
    return FileResponse(DATA_DIR/"images"/examples[index])


@app.post("/api/predict")
def predict(file: UploadFile):
    limit = 10 * 1024**2
    raw = file.file.read(limit+1)
    if len(raw)>limit:
        raise HTTPException(413, "Limite de 10 Mo par photo.")
    try:
        with Image.open(BytesIO(raw)) as img:
            if img.format not in ("JPEG","PNG") or img.width*img.height > 24000000:
                raise ValueError()
            img.verify()
        result = int(bundle["model"].predict([raw])[0])
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError, cv2.error):
        raise HTTPException(422, "Photo illisible. Utilisez un JPG ou PNG de 24 mégapixels maximum.")
    return {"label": bundle["labels"][result]}


if (ROOT/"frontend/dist/index.html").exists():
    app.mount("/", StaticFiles(directory=ROOT/"frontend/dist", html=True))
