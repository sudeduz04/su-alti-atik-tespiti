"""RGB uint8 görüntüler için SeaClear ön işleme yöntemleri."""
import numpy as np
import cv2


def balance(rgb):
    means = np.array(cv2.mean(rgb)[:3])
    gains = np.clip(means.mean() / np.maximum(means, 1), .5, 2)
    return np.clip(rgb * gains.astype(np.float32), 0, 255).astype(np.uint8)


def denoise(rgb):
    return cv2.bilateralFilter(rgb, 7, 50, 50)


def contrast(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def combined(rgb):
    return contrast(denoise(balance(rgb)))


def histogram(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return np.bincount(gray.ravel(), minlength=256).tolist()


def regions(boxes, width, height):
    grid = np.zeros((3, 3), dtype=int)
    for x, y, r, b, *_ in boxes:
        grid[min(2, int(1.5*(y+b)/height)), min(2, int(1.5*(x+r)/width))] += 1
    return grid.ravel().tolist()
