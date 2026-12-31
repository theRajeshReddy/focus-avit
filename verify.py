"""Independent CPU DAVIS scoring used by both benchmark verifiers."""
import math

import cv2
import numpy as np

cv2.setNumThreads(1)


def score_mask_official(p, g):
    u = cv2.countNonZero((p | g).view(np.uint8))
    j = cv2.countNonZero((p & g).view(np.uint8)) / u if u else 1.0
    h, w = g.shape
    r = math.ceil(0.008 * math.hypot(h, w))
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    kern = np.uint8(x * x + y * y <= r * r)

    def edge(m):
        m = m.view(np.uint8)
        padded = cv2.copyMakeBorder(m, 0, 1, 0, 1, cv2.BORDER_REPLICATE)
        return m ^ padded[1:, 1:] | m ^ padded[:-1, 1:] | m ^ padded[1:, :-1]
    a, b = (edge(p), edge(g))
    na, nb = (cv2.countNonZero(a), cv2.countNonZero(b))
    if not na or not nb:
        return (j, float(na == nb))
    precision = cv2.countNonZero(a & cv2.dilate(b, kern)) / na
    recall = cv2.countNonZero(b & cv2.dilate(a, kern)) / nb
    return (j, 2 * precision * recall / (precision + recall) if precision + recall else 0.0)
