import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from src.dataset import BASE_DIR
from src.splits import official_split


def save(name):
    plt.tight_layout()
    plt.savefig(BASE_DIR / "outputs" / name, dpi=130)
    plt.close()


def main():
    train, _ = official_split()
    counts = train.label.value_counts().sort_index()
    bars = plt.bar(["Chats", "Chiens"], counts, color=["teal", "coral"])
    plt.bar_label(bars)
    plt.title("Oxford-IIIT Pet • Entraînement officiel")
    save("especes.png")

    sizes = []
    for path in train.image_path:
        with Image.open(path) as photo:
            sizes.append(photo.size)
    plt.scatter(*zip(*sizes), s=9, alpha=.25, color="teal")
    plt.xlabel("Largeur (pixels)")
    plt.ylabel("Hauteur (pixels)")
    plt.title("Dimensions avant redimensionnement")
    save("dimensions.png")

    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for label, row in enumerate(axes):
        sample = train[train.label == label].sample(4, random_state=42)
        for ax, (name, record) in zip(row, sample.iterrows()):
            with Image.open(record.image_path) as photo:
                ax.imshow(photo.convert("RGB"))
            ax.set_title(name.rsplit("_", 1)[0].replace("_", " "), fontsize=9)
            ax.axis("off")
    save("exemples.png")


if __name__ == "__main__":
    main()
