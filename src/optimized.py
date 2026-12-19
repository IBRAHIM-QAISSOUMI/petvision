"""SVM RBF avec noyau moyen sur les deux orientations de la photo."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from .descriptors import describe, WIDTHS


def project(x, weights, scaler=None):
    dims = sum(WIDTHS[:len(weights)])
    flat = np.ascontiguousarray(x[:, :, :dims]).reshape(-1, dims)
    if scaler is None:
        scaler = StandardScaler().fit(flat)
    z = scaler.transform(flat)
    start = 0
    for weight, width in zip(weights, WIDTHS):
        z[:, start:start+width] *= np.sqrt(weight/(sum(weights)*width))
        start += width
    return z.reshape(len(x), x.shape[1], dims), scaler


def kernel(a, b, gamma):
    # Moyenne des similarités RBF, avec une ou deux orientations par image.
    out = np.zeros((len(a), len(b)), dtype=np.float32)
    for i in range(a.shape[1]):
        u = np.ascontiguousarray(a[:, i])
        for j in range(b.shape[1]):
            v = np.ascontiguousarray(b[:, j])
            d = u @ v.T
            d *= -2
            d += np.einsum("ij,ij->i", u, u)[:, None]
            d += np.einsum("ij,ij->i", v, v)[None, :]
            np.maximum(d, 0, out=d)
            d *= -gamma
            np.exp(d, out=d)
            out += d
    out /= a.shape[1]*b.shape[1]
    return out


def classifier(c):
    return SVC(kernel="precomputed", C=c, class_weight="balanced", cache_size=64)


class PhotoSVM:
    def __init__(self, x, y, cfg):
        self.cfg = cfg
        z, self.scaler = project(x[:, :1+int(cfg["mirror"])], cfg["weights"])
        # Construction par tranches pour limiter le pic de mémoire.
        gram = np.empty((len(z), len(z)), dtype=np.float64)
        for i in range(0, len(z), 192):
            gram[i:i+192] = kernel(z[i:i+192], z, cfg["gamma"])
        svc = classifier(cfg["C"]).fit(gram, y)
        self.support = z[svc.support_]
        self.coef = svc.dual_coef_[0].copy()
        self.intercept = float(svc.intercept_[0])
        assert list(svc.classes_) == [0, 1]
        np.testing.assert_allclose(self.score_features(x[:10]), svc.decision_function(gram[:10]),
                                   atol=1e-4)

    def score_features(self, x):
        cfg = self.cfg
        z, _ = project(x[:, :1+int(cfg["mirror"])], cfg["weights"], self.scaler)
        return kernel(z, self.support, cfg["gamma"]) @ self.coef + self.intercept

    def decision_function(self, images):
        cfg = self.cfg
        x = np.stack([describe(raw, len(cfg["weights"]), cfg["mirror"]) for raw in images])
        return self.score_features(x)

    def predict(self, images):
        return (self.decision_function(images) >= self.cfg["threshold"]).astype(int)
