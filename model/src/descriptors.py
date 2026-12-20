"""Descripteurs classiques de V1 et extensions, sans apprentissage."""
import cv2
import numpy as np

# 58 motifs uniformes LBP (au plus deux transitions), plus une case pour les autres.
codes = np.arange(256)
uniform = [i for i in codes if int(i ^ (((i << 1) | (i >> 7)) & 255)).bit_count() <= 2]
LUT = np.full(256, 58, np.uint8)
LUT[uniform] = np.arange(58)
HOG = cv2.HOGDescriptor((64, 64), (32, 32), (16, 16), (16, 16), 9)
FINE = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)
WIDTHS = (372, 372, 885, 900)


def classic(image):
    small = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    edges = HOG.compute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)).ravel()
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = [cv2.calcHist([hsv], [i], None, [16], [0, limit]).ravel()
            for i, limit in enumerate((180, 256, 256))]
    return np.concatenate([edges, np.concatenate(hist) / 4096])


def texture(gray):
    parts = []
    for radius in (1, 2, 4):
        # Décalages sur un cercle et interpolation bilinéaire entre pixels.
        center = gray[4:-4, 4:-4]
        code = np.zeros_like(center)
        for bit in range(8):
            angle = bit*np.pi/4
            matrix = np.float32([[1, 0, 4+radius*np.cos(angle)],
                                 [0, 1, 4+radius*np.sin(angle)]])
            neighbor = cv2.warpAffine(gray, matrix, center.shape[::-1],
                                      flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            code |= (neighbor >= center).astype(np.uint8) << bit
        pattern = LUT[code]
        cells = [pattern] + [c for row in np.vsplit(pattern, 2) for c in np.hsplit(row, 2)]
        for cell in cells:
            parts.append(np.sqrt(np.bincount(cell.ravel(), minlength=59) / cell.size))
    return np.concatenate(parts).astype(np.float32)


def describe(raw, count=4, mirror=True):
    if not raw:
        raise ValueError("Fichier vide")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Image illisible")
    h, w = img.shape[:2]
    crop = img[h//6:h-h//6, w//6:w-w//6]
    if count >= 3:
        gray = cv2.cvtColor(cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
    views = []
    for flip in range(1+int(mirror)):
        def view(im):
            return cv2.flip(im, 1) if flip else im
        blocks = [classic(view(img))]
        if count >= 2:
            blocks.append(classic(view(crop)))
        if count >= 3:
            blocks.append(texture(view(gray)))
        if count >= 4:
            fine = cv2.resize(view(gray), (48, 48), interpolation=cv2.INTER_AREA)
            blocks.append(FINE.compute(fine).ravel())
        views.append(np.concatenate(blocks))
    return np.stack(views)
