import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "raw"

IMAGES_DIR = DATA_DIR / "images"

ANNOTATIONS_FILE = DATA_DIR / "annotations" / "list.txt"


df = pd.read_csv(
    ANNOTATIONS_FILE,
    sep=r"\s+",
    comment="#",
    names=["image", "class_id", "species", "breed_id"]
)


print(df.head())

print("Nombre total :", len(df))

print("Dimensions :", df.shape)

print(df["species"].value_counts())


print("\n--- Verification des donnees ---")

print("Valeurs manquantes :")
print(df.isnull().sum())

print("Lignes dupliquees :", df.duplicated().sum())

print("Noms d'images dupliques :", df["image"].duplicated().sum())

images = {file.stem for file in IMAGES_DIR.glob("*.jpg")}

annotations = set(df["image"])

images_without_labels = images - annotations

missing_images = annotations - images

print("Images sans labels :", len(images_without_labels))

print("Images manquantes :", len(missing_images))

print("Exemples sans labels :", sorted(images_without_labels)[:5])

print("\n--- Preparation des donnees ---")

df["label"] = df["species"].map({
    1: 0,
    2: 1
})

df["image_path"] = df["image"].apply(
    lambda name: IMAGES_DIR / f"{name}.jpg"
)

print(df.head())

print("\nDistribution des labels :")
print(df["label"].value_counts())

print("\nExemple de chemin :")
print(df["image_path"].iloc[0])