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
