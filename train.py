import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from src.dataset import BASE_DIR
from src.splits import official_split
from src.features import PetFeatures

OUT = BASE_DIR / "outputs"
SEED = 42


def models():
    return {
        "Logistic": LogisticRegression(C=0.01, max_iter=500, class_weight="balanced"),
        "SVM": SVC(class_weight="balanced"),
        "KNN": KNeighborsClassifier(n_neighbors=11),
        "Forest": RandomForestClassifier(n_estimators=120, random_state=SEED,
                                         class_weight="balanced", n_jobs=2)
    }


def evaluate(model, X, y, name, ax):
    pred = model.predict(X)
    score = (model.decision_function(X) if hasattr(model, "decision_function")
             else model.predict_proba(X)[:, 1])
    auc = roc_auc_score(y, score)
    fpr, tpr, _ = roc_curve(y, score)
    ax.plot(fpr, tpr, label=f"{name} ({auc:.3f})")
    return dict(accuracy=float(accuracy_score(y, pred)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)), auc=float(auc))


def save_roc(fig, ax, stage):
    ax.plot([0, 1], [0, 1], "k--")
    ax.set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs",
           title="Courbes ROC • " + stage)
    ax.legend(fontsize=8)
    fig.savefig(OUT / f"roc_{stage}.png", bbox_inches="tight")
    plt.close(fig)


def main():
    train, test = official_split()
    y = train.label.to_numpy()
    fit, val = train_test_split(np.arange(len(y)), test_size=0.2,
                                stratify=y, random_state=SEED)
    results = {}
    fig, ax = plt.subplots(figsize=(8, 6))
    for variant in ("HOG", "HOG+HSV"):
        print("Extraction", variant, flush=True)
        features = PetFeatures(variant)
        X = features.fit_transform(p.read_bytes() for p in train.image_path)
        for name, estimator in models().items():
            model = make_pipeline(StandardScaler(), estimator)
            model.fit(X[fit], y[fit])
            key = name + " " + variant
            results[key] = evaluate(model, X[val], y[val], key, ax)
            print(key, results[key], flush=True)
    save_roc(fig, ax, "validation")
    best = max(results, key=lambda k: results[k]["auc"])
    name, variant = best.split()
    print("Choix final", best, flush=True)
    pipeline = make_pipeline(PetFeatures(variant), StandardScaler(), models()[name])
    pipeline.fit([p.read_bytes() for p in train.image_path], y)
    path = BASE_DIR / "models" / "petvision.joblib"
    joblib.dump(dict(model=pipeline, labels=["Chat", "Chien"], best=best), path)
    pipeline = joblib.load(path)["model"]
    X_test = pipeline[0].transform(p.read_bytes() for p in test.image_path)
    fig, ax = plt.subplots()
    final = evaluate(pipeline[1:], X_test, test.label, best, ax)
    save_roc(fig, ax, "test")
    display = ConfusionMatrixDisplay.from_predictions(
        test.label, pipeline[1:].predict(X_test), display_labels=["Chat", "Chien"],
        cmap="Blues", colorbar=False)
    display.figure_.savefig(OUT / "confusion.png", bbox_inches="tight")
    metrics = dict(seed=SEED, fit=len(fit), validation_size=len(val), refit=len(y),
                   test_size=len(test), validation=results, best=best, test=final)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    print("Test", final)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
