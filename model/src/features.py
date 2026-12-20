import cv2
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class PetFeatures(TransformerMixin, BaseEstimator):
    """Même entrée pendant l'entraînement et la démo : octets JPEG ou PNG."""
    def __init__(self, variant="HOG", size=64, bins=16):
        self.variant = variant
        self.size = size
        self.bins = bins

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        window = (self.size, self.size)
        hog = cv2.HOGDescriptor(window, (32, 32), (16, 16), (16, 16), 9)
        rows = []
        for raw in X:
            if not raw:
                raise ValueError("Fichier vide")
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Image illisible")
            small = cv2.resize(image, window, interpolation=cv2.INTER_AREA)
            edges = hog.compute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)).ravel()
            if self.variant == "HOG+HSV":
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                hist = [cv2.calcHist([hsv], [i], None, [self.bins], [0, limit]).ravel()
                        for i, limit in enumerate((180, 256, 256))]
                edges = np.concatenate([edges, np.concatenate(hist) / self.size**2])
            rows.append(edges)
        return np.stack(rows)
