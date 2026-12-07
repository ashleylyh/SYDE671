"""Image derivatives for the brightness constancy equation Ix*u + Iy*v + It = 0."""

import numpy as np
from scipy.ndimage import correlate1d, gaussian_filter

from .config import AVERAGE_FRAMES, KERNEL, SMOOTH_SIGMA


def image_derivatives(I1, I2, smooth_sigma=SMOOTH_SIGMA, average_frames=AVERAGE_FRAMES, kernel=KERNEL):
    """Return Ix, Iy, It (each H x W) for grayscale frames I1, I2 in [0, 1]."""
    I1 = np.asarray(I1, dtype=np.float64)
    I2 = np.asarray(I2, dtype=np.float64)

    # 1. Optional blur of both frames: less noise, and the linear approximation holds for larger motion.
    if smooth_sigma > 0:
        I1 = gaussian_filter(I1, smooth_sigma, mode="nearest")
        I2 = gaussian_filter(I2, smooth_sigma, mode="nearest")

    # 2. It = I2 - I1 estimates the derivative halfway between the frames; the frame average
    #    puts Ix, Iy at the same moment.
    I = 0.5 * (I1 + I2) if average_frames else I1

    # 3. Spatial derivatives (axis 1 = x, axis 0 = y), both in intensity per pixel.
    if kernel == "central":                 # (I[x+1] - I[x-1]) / 2
        Ix = np.gradient(I, axis=1)
        Iy = np.gradient(I, axis=0)
    elif kernel == "sobel":                 # Sobel / 8: central difference, smoothed by [1, 2, 1] / 4 across it
        diff, smooth = np.array([-0.5, 0.0, 0.5]), np.array([0.25, 0.5, 0.25])
        Ix = correlate1d(correlate1d(I, diff, axis=1, mode="nearest"), smooth, axis=0, mode="nearest")
        Iy = correlate1d(correlate1d(I, diff, axis=0, mode="nearest"), smooth, axis=1, mode="nearest")
    else:
        raise ValueError(f"unknown kernel {kernel!r}")

    It = I2 - I1
    return Ix, Iy, It
