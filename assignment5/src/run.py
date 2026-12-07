"""Run every experiment, save results/images/*.png and results/data.json, and update index.html.

    cd assignment5/src
    uv run python run.py              # everything
    uv run python run.py lk hs        # only some steps: frames, lk, hs, study (the page is always updated)
"""

import html
import inspect
import json
import re
import sys
import time

import numpy as np
from scipy.ndimage import map_coordinates

from flow import derivatives, horn_schunck, lucas_kanade
from flow.config import (AVERAGE_FRAMES, DERIVATIVE_STUDY, HS_SOLVER, IMAGES, KERNEL, LAMBDA, LAMBDA_SWEEP,
                         LAMBDA_TUNED, PAGE, PAIRS, RESULTS, SMOOTH_SIGMA, SPHERE_GT, WINDOW_SWEEP)
from flow.io import load_gray, load_rgb, read_pcm
from flow.viz import quiver_plot, save_frame

DATA_JSON = RESULTS / "data.json"
GT = read_pcm(SPHERE_GT)
MOVING = np.hypot(*GT) > 0.05                       # sphere pixels that move


def timed(fn, *args, **kwargs):
    start = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - start


def endpoint_error(u, v):
    """Mean |(u, v) - ground truth| over the sphere's moving pixels where flow was computed."""
    ok = MOVING & np.isfinite(u)
    return float(np.hypot(u - GT[0], v - GT[1])[ok].mean())


def warp_error(I1, I2, u, v, border=10):
    """Mean |I2(x + u, y + v) - I1(x, y)| over pixels with flow, away from the border (for pairs without ground truth)."""
    H, W = I1.shape
    y, x = np.mgrid[0:H, 0:W].astype(float)
    ok = np.isfinite(u)
    ok[:border], ok[-border:], ok[:, :border], ok[:, -border:] = False, False, False, False
    warped = map_coordinates(I2, [y + np.nan_to_num(v), x + np.nan_to_num(u)], order=1, mode="nearest")
    return float(np.abs(warped - I1)[ok].mean())


def stats(pair, u, v, seconds):
    ok = np.isfinite(u)
    mag = np.hypot(u[ok], v[ok])
    return {"valid_fraction": float(ok.mean()), "median_mag": float(np.median(mag)),
            "p95_mag": float(np.percentile(mag, 95)), "seconds": round(seconds, 3),
            "epe": endpoint_error(u, v) if pair.key == "sphere" else None}


def frames(pair):
    return load_gray(pair.frame1), load_gray(pair.frame2)


# ---------------------------------------------------------------- steps

def run_frames(data):
    for pair in PAIRS:
        save_frame(load_rgb(pair.frame1), IMAGES / "frames" / f"{pair.key}_1.png")
    sphere = PAIRS[1]
    quiver_plot(load_gray(sphere.frame1), *GT, IMAGES / "sphere_gt.png", "Sphere ground truth (sphere.1.pcm)")


def run_lk(data):
    """The 6 required plots, then the window-size sweep. Plots of one pair share an arrow gain."""
    data["lk"] = {"runs": {}, "sweep": {}}
    for pair in PAIRS:
        I1, I2 = frames(pair)
        for group, windows, folder in (("runs", pair.windows, IMAGES), ("sweep", WINDOW_SWEEP, IMAGES / "sweep")):
            gain = None
            for w, h in windows:
                (u, v), secs = timed(lucas_kanade.optical_flow, I1, I2, (w, h))
                tag = f"{w}x{h}"
                gain = quiver_plot(I1, u, v, folder / f"lk_{pair.key}_{tag}.png", f"LK  {pair.name}  window {tag}", gain)
                data["lk"][group][f"{pair.key}_{tag}"] = stats(pair, u, v, secs)
        print(f"LK {pair.key} done")


def run_hs(data):
    """lambda = 150 and the tuned lambda for each pair, then the lambda sweep."""
    labels = {"cg": "Preconditioned conjugate gradient on the linear system ∂E/∂u = ∂E/∂v = 0",
              "jacobi": "Jacobi: the classic Horn–Schunck update"}
    data["hs"] = {"runs": {}, "tuned": {}, "sweep": {}, "solver_label": labels[HS_SOLVER]}
    for pair in PAIRS:
        I1, I2 = frames(pair)
        for group, lam, name in (("runs", LAMBDA, f"hs_{pair.key}"), ("tuned", LAMBDA_TUNED, f"hs_{pair.key}_tuned")):
            (u, v), secs = timed(horn_schunck.horn_schunck, I1, I2, lam)
            quiver_plot(I1, u, v, IMAGES / f"{name}.png", f"HS  {pair.name}  lambda {lam:g}")
            data["hs"][group][pair.key] = stats(pair, u, v, secs)
        gain = None
        for lam in LAMBDA_SWEEP:
            (u, v), secs = timed(horn_schunck.horn_schunck, I1, I2, lam)
            gain = quiver_plot(I1, u, v, IMAGES / "sweep" / f"hs_{pair.key}_lam{lam:g}.png",
                               f"HS  {pair.name}  lambda {lam:g}", gain)
            data["hs"]["sweep"][f"{pair.key}_lam{lam:g}"] = stats(pair, u, v, secs)
        print(f"HS {pair.key} done")


def run_study(data):
    """Score each derivative setting: sphere error (LK 15x15, HS tuned lambda), synth LK coverage (9x9),
    corridor warp error (LK 15x15, HS tuned lambda)."""
    y1, y2 = frames(PAIRS[0])
    s1, s2 = frames(PAIRS[1])
    c1, c2 = frames(PAIRS[2])
    rows = []
    for label, sigma, avg, kernel in DERIVATIVE_STUDY:
        opts = {"smooth_sigma": sigma, "average_frames": avg, "kernel": kernel}
        lk_c = lucas_kanade.optical_flow(c1, c2, (15, 15), deriv_opts=opts)
        hs_c = horn_schunck.horn_schunck(c1, c2, LAMBDA_TUNED, deriv_opts=opts)
        rows.append({
            "label": label, **opts,
            "lk_sphere_epe": endpoint_error(*lucas_kanade.optical_flow(s1, s2, (15, 15), deriv_opts=opts)),
            "hs_sphere_epe": endpoint_error(*horn_schunck.horn_schunck(s1, s2, LAMBDA_TUNED, deriv_opts=opts)),
            "lk_synth_cov": float(np.isfinite(lucas_kanade.optical_flow(y1, y2, (9, 9), deriv_opts=opts)[0]).mean()),
            "lk_corridor_warp": warp_error(c1, c2, *lk_c),
            "hs_corridor_warp": warp_error(c1, c2, *hs_c),
        })
    data["study"] = {"rows": rows, "lambda": LAMBDA_TUNED}
    print("study done")


# ---------------------------------------------------------------- page

def update_page(data):
    """Fill the page's code blocks, data-k cells and derivative-study table from the current code and data."""
    if not PAGE.exists():
        return
    page = PAGE.read_text()

    # Code blocks between <!-- code:start NAME --> and the next </code></pre>
    for name, fn in (("derivatives", derivatives.image_derivatives), ("lk", lucas_kanade.optical_flow),
                     ("hs", horn_schunck.horn_schunck)):
        src = html.escape(inspect.getsource(fn).rstrip(), quote=False)
        page = re.sub(rf"(<!-- code:start {name} -->.*?<pre class=\"code\"><code>).*?(</code></pre>)",
                      lambda m, src=src: m.group(1) + src + m.group(2), page, flags=re.S)

    # Numbers: <td data-k="lk.runs.sphere_15x15.epe">  (data-f="pct" shows a percentage)
    flat = {}

    def flatten(d, prefix=""):
        for k, val in d.items():
            flatten(val, f"{prefix}{k}.") if isinstance(val, dict) else flat.__setitem__(prefix + k, val)

    flatten(data)

    def fill(m):
        val = flat.get(m["key"])
        if val is None:
            text = "—"
        elif "data-f=\"pct\"" in m["open"]:
            text = f"{val:.1%}"
        else:
            text = f"{val:.3g}" if isinstance(val, float) else str(val)
        return m["open"] + text + m["close"]

    page = re.sub(r'(?P<open><(?P<tag>td|span)[^>]*data-k="(?P<key>[^"]+)"[^>]*>)[^<]*(?P<close></(?P=tag)>)', fill, page)

    # Derivative-study table between <!-- generated:study start --> and <!-- generated:study end -->
    if "study" in data:
        cols = (("lk_sphere_epe", "Sphere LK error (px)", min, "{:.3f}"), ("hs_sphere_epe", "Sphere HS error (px)", min, "{:.3f}"),
                ("lk_synth_cov", "Synth LK coverage", max, "{:.0%}"), ("lk_corridor_warp", "Corridor LK warp error", min, "{:.4f}"),
                ("hs_corridor_warp", "Corridor HS warp error", min, "{:.4f}"))
        rows = data["study"]["rows"]
        best = {k: pick(r[k] for r in rows) for k, _, pick, _ in cols}
        lines = []
        for r in rows:
            chosen = (r["smooth_sigma"], r["average_frames"], r["kernel"]) == (SMOOTH_SIGMA, AVERAGE_FRAMES, KERNEL)
            cells = "".join(f'<td class="num">{"<b>%s</b>" if r[k] == best[k] else "%s"}</td>' % fmt.format(r[k])
                            for k, _, _, fmt in cols)
            attr, note = (' class="chosen"', " (used)") if chosen else ("", "")
            lines.append(f'<tr{attr}><td>{r["label"]}{note}</td>{cells}</tr>')
        head = "".join(f"<th>{h}</th>" for _, h, _, _ in cols)
        table = (f'<div class="table-wrap"><table>\n<thead><tr><th>Setting</th>{head}</tr></thead>\n<tbody>\n'
                 + "\n".join(lines) + "\n</tbody></table></div>")
        page = re.sub(r"(<!-- generated:study start -->).*?(<!-- generated:study end -->)",
                      lambda m: f"{m.group(1)}\n{table}\n{m.group(2)}", page, flags=re.S)

    PAGE.write_text(page)
    print("page updated")


STEPS = {"frames": run_frames, "lk": run_lk, "hs": run_hs, "study": run_study}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(STEPS)
    data = json.loads(DATA_JSON.read_text()) if DATA_JSON.exists() else {}
    data["derivatives"] = {
        "smoothing": f"Gaussian, σ = {SMOOTH_SIGMA:g} px, on both frames" if SMOOTH_SIGMA > 0 else "None",
        "frames": "(I1 + I2) / 2" if AVERAGE_FRAMES else "I1",
        "kernel": {"central": "Central differences (I[x+1] − I[x−1]) / 2", "sobel": "Sobel, divided by 8"}[KERNEL],
    }
    for step in wanted:
        STEPS[step](data)
    RESULTS.mkdir(exist_ok=True)
    DATA_JSON.write_text(json.dumps(data, indent=2))
    update_page(data)
