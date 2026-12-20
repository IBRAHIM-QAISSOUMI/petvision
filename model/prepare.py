"""Cache de trainval uniquement. Les indices suivent le fichier Oxford."""
from pathlib import Path
import hashlib
import cv2
import numpy as np
from src.splits import official_split
from src.descriptors import describe, WIDTHS

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "outputs" / "trainval.npy"


def cache(train):
    digest = hashlib.sha256((ROOT / "src/descriptors.py").read_bytes())
    for p in train.image_path:
        s = p.stat()
        digest.update(f"{p.name}-{s.st_size}-{s.st_mtime_ns}".encode())
    stamp = CACHE.with_suffix(".sha256")
    if CACHE.exists() and stamp.exists() and stamp.read_text() == digest.hexdigest():
        return np.load(CACHE, mmap_mode="r")
    temp = CACHE.with_suffix(".part")
    x = np.lib.format.open_memmap(temp, mode="w+", dtype="float32",
                                 shape=(len(train), 2, sum(WIDTHS)))
    for i, p in enumerate(train.image_path):
        x[i] = describe(p.read_bytes())
        if (i+1) % 500 == 0:
            print("Extraction", i+1, flush=True)
    x.flush()
    del x
    temp.replace(CACHE)
    stamp.write_text(digest.hexdigest())
    return np.load(CACHE, mmap_mode="r")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    print(cache(official_split()[0]).shape)
