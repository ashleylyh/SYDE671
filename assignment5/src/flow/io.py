"""Image and ground-truth loading. Frames are converted to grayscale in [0, 1] (PDF overview)."""

from pathlib import Path

import numpy as np


def read_netpbm(path):
    """Pixels and maxval of a binary PGM (P5) or PPM (P6), including 16-bit files."""
    data = Path(path).read_bytes()
    tokens, pos = [], 0
    while len(tokens) < 4:                          # magic, width, height, maxval
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":               # comment line
            pos = data.index(b"\n", pos) + 1
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        tokens.append(data[pos:end])
        pos = end
    magic, w, h, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    channels = {b"P5": 1, b"P6": 3}[magic]
    pixels = np.frombuffer(data, dtype=">u2" if maxval > 255 else "u1", count=w * h * channels, offset=pos + 1)
    return pixels.reshape((h, w) if channels == 1 else (h, w, 3)), maxval


def load_gray(path):
    """Grayscale image in [0, 1]. Divides by the file's maxval (65535 for the 16-bit corridor frames)."""
    img, maxval = read_netpbm(path)
    img = img.astype(np.float64) / maxval
    if img.ndim == 3:
        img = img @ np.array([0.299, 0.587, 0.114])     # ITU-R 601 luma
    return img


def load_rgb(path):
    """Image as stored (RGB or gray) in [0, 1], for display."""
    img, maxval = read_netpbm(path)
    return img.astype(np.float64) / maxval


def read_pcm(path):
    """Ground-truth flow (u, v) from a 'PC' file: header 'PC\\nW H\\nmax\\n', then W*H (u, v) float32 pairs."""
    magic, size, _, body = Path(path).read_bytes().split(b"\n", 3)
    assert magic == b"PC", f"{path} is not a PC flow file"
    w, h = map(int, size.split())
    uv = np.frombuffer(body, dtype="<f4", count=w * h * 2).reshape(h, w, 2).astype(np.float64)
    return uv[..., 0], uv[..., 1]
