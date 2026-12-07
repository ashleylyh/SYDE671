"""Quiver plots of (u, v) on the first frame."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def quiver_plot(image, u, v, out: Path, title="", gain=None):
    """Save a quiver plot and return the arrow gain used.

    Arrows are drawn on a grid (about 32 per side) in image coordinates (x right, y down) and scaled by `gain`;
    by default the 95th-percentile arrow is one grid step long. NaN flow gets no arrow and is washed out in white.
    """
    H, W = u.shape
    step = max(4, round(max(H, W) / 32))
    ys, xs = np.mgrid[step // 2:H:step, step // 2:W:step]
    us, vs = u[ys, xs], v[ys, xs]
    ok = np.isfinite(us) & np.isfinite(vs)
    if gain is None:
        p95 = np.percentile(np.hypot(us[ok], vs[ok]), 95) if ok.any() else 0.0
        gain = step / p95 if p95 > 1e-9 else 1.0

    fig, ax = plt.subplots(figsize=(6, 6 * H / W), dpi=150)
    ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    missing = ~(np.isfinite(u) & np.isfinite(v))
    if missing.any():
        overlay = np.zeros((H, W, 4))
        overlay[missing] = (1, 1, 1, 0.6)
        ax.imshow(overlay, interpolation="nearest")
    ax.quiver(xs[ok], ys[ok], us[ok] * gain, vs[ok] * gain, color="#d9480f", angles="xy", scale_units="xy",
              scale=1, width=0.0035, headwidth=4, headlength=4.5)
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)
    ax.text(0.01, 0.01, f"arrows x{gain:.3g}", transform=ax.transAxes, fontsize=7, color="white",
            bbox=dict(facecolor="black", alpha=0.5, pad=2, edgecolor="none"))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return float(gain)


def save_frame(image, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(out, np.clip(image, 0, 1), cmap="gray" if image.ndim == 2 else None, vmin=0, vmax=1)
