import pandas as pd
from .dataset import ANNOTATIONS_FILE, df, missing_images


def official_split():
    fields = ["image", "class_id", "species", "breed_id"]
    parts = [
        pd.read_csv(ANNOTATIONS_FILE.with_name(name + ".txt"),
                    sep=r"\s+", names=fields, comment="#")
        for name in ("trainval", "test")
    ]
    combined = pd.concat(parts)
    if (missing_images or df.label.isna().any() or df.image.duplicated().any()
            or combined.image.duplicated().any() or df[fields].isna().any().any()):
        raise ValueError("Image absente, espèce invalide ou identifiant répété")
    indexed = df.set_index("image")
    if not indexed[fields[1:]].sort_index().equals(combined.set_index("image").sort_index()):
        raise ValueError("Désaccord entre list.txt et les partitions officielles")
    return tuple(indexed.loc[part.image] for part in parts)
