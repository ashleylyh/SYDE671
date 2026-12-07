"""Part A: single-scale Lucas-Kanade optical flow."""

import numpy as np
from scipy.ndimage import uniform_filter

from .config import THRESHOLD
from .derivatives import image_derivatives


def optical_flow(I1, I2, windowSize, threshold=THRESHOLD, deriv_opts=None):
    """[u, v] = optical_flow(I1, I2, windowSize), windowSize = (width, height).

    u, v are NaN where the smallest eigenvalue of A^T A is below the threshold.
    deriv_opts optionally overrides the image_derivatives settings.
    """
    Ix, Iy, It = image_derivatives(I1, I2, **(deriv_opts or {}))
    w, h = windowSize

    # Window sums at every pixel (box filter x area; zero padding, so border windows sum only in-image pixels)
    def window_sum(a):
        return uniform_filter(a, size=(h, w), mode="constant") * (w * h)

    Sxx, Sxy, Syy = window_sum(Ix * Ix), window_sum(Ix * Iy), window_sum(Iy * Iy)
    Sxt, Syt = window_sum(Ix * It), window_sum(Iy * It)

    # Normal equations: [[Sxx, Sxy], [Sxy, Syy]] [u, v]^T = -[Sxt, Syt]^T
    lambda_min = 0.5 * (Sxx + Syy) - np.sqrt((0.5 * (Sxx - Syy)) ** 2 + Sxy ** 2)
    valid = lambda_min >= threshold

    det = np.where(valid, Sxx * Syy - Sxy ** 2, 1.0)    # det >= threshold^2 where valid
    u = np.where(valid, (-Syy * Sxt + Sxy * Syt) / det, np.nan)
    v = np.where(valid, (Sxy * Sxt - Sxx * Syt) / det, np.nan)
    return u, v
