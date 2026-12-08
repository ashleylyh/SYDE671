"""Image derivatives for the brightness constancy equation Ix*u + Iy*v + It = 0.

LK uses image_derivatives (first frame); HS uses hs_derivatives (classical 2 x 2 x 2 cube, both frames).
"""

import numpy as np


def image_derivatives(I1, I2):
    """Lucas-Kanade derivatives: Ix, Iy, It (each H x W) for grayscale frames I1, I2 in [0, 1]."""
    I1 = np.asarray(I1, dtype=np.float64)
    I2 = np.asarray(I2, dtype=np.float64)

    # Spatial derivatives of I1 by central differences (I[x+1] - I[x-1]) / 2 (axis 1 = x, axis 0 = y);
    # np.gradient uses one-sided differences on the image edge.
    Ix = np.gradient(I1, axis=1)
    Iy = np.gradient(I1, axis=0)

    # Temporal derivative: frame difference.
    It = I2 - I1
    return Ix, Iy, It


def hs_derivatives(I1, I2):
    """Horn-Schunck (1981) derivatives: Ix, Iy, It (each H x W) from the 2 x 2 x 2 cube of both frames.

    Each one averages four first differences, so all three sit at the cube's centre.
    The last row and column are repeated (edge padding), so differences across the image edge are 0.
    """
    p1 = np.pad(np.asarray(I1, dtype=np.float64), ((0, 1), (0, 1)), mode="edge")
    p2 = np.pad(np.asarray(I2, dtype=np.float64), ((0, 1), (0, 1)), mode="edge")

    def corners(p):                     # I(x, y), I(x+1, y), I(x, y+1), I(x+1, y+1)
        return p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]

    a1, b1, c1, d1 = corners(p1)
    a2, b2, c2, d2 = corners(p2)
    Ix = 0.25 * ((b1 - a1) + (d1 - c1) + (b2 - a2) + (d2 - c2))
    Iy = 0.25 * ((c1 - a1) + (d1 - b1) + (c2 - a2) + (d2 - b2))
    It = 0.25 * ((a2 - a1) + (b2 - b1) + (c2 - c1) + (d2 - d1))
    return Ix, Iy, It
