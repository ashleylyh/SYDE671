"""Image derivatives for the brightness constancy equation Ix*u + Iy*v + It = 0."""

import numpy as np


def image_derivatives(I1, I2):
    """Return Ix, Iy, It (each H x W) for grayscale frames I1, I2 in [0, 1]."""
    I1 = np.asarray(I1, dtype=np.float64)
    I2 = np.asarray(I2, dtype=np.float64)

    # Spatial derivatives of I1 by central differences (I[x+1] - I[x-1]) / 2 (axis 1 = x, axis 0 = y).
    Ix = np.gradient(I1, axis=1)
    Iy = np.gradient(I1, axis=0)

    # Temporal derivative: frame difference.
    It = I2 - I1
    return Ix, Iy, It
