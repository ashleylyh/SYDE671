"""Paths, parameters and the runs the PDF asks for."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # assignment5/
DATA = ROOT / "data"
RESULTS = ROOT / "results"
IMAGES = RESULTS / "images"
PAGE = ROOT / "index.html"
SPHERE_GT = DATA / "sphere" / "sphere.1.pcm"        # ground-truth flow for sphere.0 -> sphere.1

THRESHOLD = 0.01        # LK: smallest-eigenvalue threshold (PDF default)
LAMBDA = 150.0          # HS: smoothness weight (PDF starting value)
LAMBDA_TUNED = 1e-3     # HS: weight suited to intensities in [0, 1]
HS_SOLVER = "cg"        # HS: "cg" (conjugate gradient) or "jacobi" (classic update)

# Image derivatives, shared by LK and HS (chosen with the derivative study below)
SMOOTH_SIGMA = 0.5      # Gaussian blur of both frames, in pixels (0 = off)
AVERAGE_FRAMES = True   # spatial derivatives of (I1 + I2) / 2 instead of I1
KERNEL = "sobel"        # "central" or "sobel"


@dataclass(frozen=True)
class Pair:
    key: str            # used in file names
    name: str           # label on the page
    frame1: Path
    frame2: Path
    windows: tuple      # LK window sizes (width, height) from the PDF


PAIRS = (
    Pair("synth", "Synth", DATA / "synth" / "synth_000.pgm", DATA / "synth" / "synth_001.pgm", ((9, 9), (15, 15))),
    Pair("sphere", "Sphere", DATA / "sphere" / "sphere.0.ppm", DATA / "sphere" / "sphere.1.ppm", ((15, 15), (21, 21))),
    Pair("corridor", "Corridor", DATA / "corridor" / "bt.000.pgm", DATA / "corridor" / "bt.001.pgm", ((15, 15), (21, 21))),
)

WINDOW_SWEEP = ((5, 5), (9, 9), (15, 15), (21, 21), (31, 31))
LAMBDA_SWEEP = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 150.0)

# Derivative study: each change on its own, then combined. (label, smooth_sigma, average_frames, kernel)
DERIVATIVE_STUDY = (
    ("Baseline", 0.0, False, "central"),
    ("Sobel", 0.0, False, "sobel"),
    ("Frame average", 0.0, True, "central"),
    ("Blur σ = 0.5", 0.5, False, "central"),
    ("Frame average + Sobel", 0.0, True, "sobel"),
    ("Blur σ = 0.5 + frame average + Sobel", 0.5, True, "sobel"),
    ("Blur σ = 1 + frame average + Sobel", 1.0, True, "sobel"),
)
