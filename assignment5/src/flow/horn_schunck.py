"""Part B: Horn-Schunck optical flow."""

import numpy as np

from .config import HS_SOLVER, LAMBDA
from .derivatives import image_derivatives


def neighbour_sum(a):
    """Sum of each pixel's 4-neighbours inside the image."""
    p = np.pad(a, 1)
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]


def horn_schunck(I1, I2, lam=LAMBDA, n_iter=2000, tol=1e-6, solver=HS_SOLVER, deriv_opts=None):
    """[u, v] = horn_schunck(I1, I2, lam): minimise the PDF's energy

        E = sum (Ix*u + Iy*v + It)^2 + lam * sum (squared differences of u and v between 4-neighbours)

    Setting dE/du = dE/dv = 0 at every pixel gives, with n in-image neighbours N,
        Ix (Ix u + Iy v + It) + lam * sum_N (u - u_q) = 0
        Iy (Ix u + Iy v + It) + lam * sum_N (v - v_q) = 0
    a sparse linear system solved by conjugate gradient ("cg") or the classic Jacobi update ("jacobi").
    """
    Ix, Iy, It = image_derivatives(I1, I2, **(deriv_opts or {}))
    n = neighbour_sum(np.ones_like(Ix))         # 4 inside, 3 on an edge, 2 at a corner
    denom = lam * n + Ix ** 2 + Iy ** 2
    u, v = np.zeros_like(Ix), np.zeros_like(Ix)

    if solver == "jacobi":
        # u = u_bar - Ix (Ix u_bar + Iy v_bar + It) / (lam n + Ix^2 + Iy^2), same for v
        for _ in range(n_iter):
            u_bar, v_bar = neighbour_sum(u) / n, neighbour_sum(v) / n
            r = (Ix * u_bar + Iy * v_bar + It) / denom
            u_new, v_new = u_bar - Ix * r, v_bar - Iy * r
            change = max(np.abs(u_new - u).max(), np.abs(v_new - v).max())
            u, v = u_new, v_new
            if change < tol:
                break
        return u, v

    if solver != "cg":
        raise ValueError(f"unknown solver {solver!r}")

    def apply_M(pu, pv):                        # left-hand side of the system above
        d = Ix * pu + Iy * pv
        return Ix * d + lam * (n * pu - neighbour_sum(pu)), Iy * d + lam * (n * pv - neighbour_sum(pv))

    # Preconditioned CG from u = v = 0; preconditioner: divide by lam n + Ix^2 + Iy^2.
    ru, rv = -Ix * It, -Iy * It                 # residual b - M x
    b_norm = np.sqrt((ru ** 2 + rv ** 2).sum())
    if b_norm == 0:
        return u, v
    pu, pv = ru / denom, rv / denom
    rz = (ru * pu + rv * pv).sum()
    for _ in range(n_iter):
        Mpu, Mpv = apply_M(pu, pv)
        alpha = rz / (pu * Mpu + pv * Mpv).sum()
        u, v = u + alpha * pu, v + alpha * pv
        ru, rv = ru - alpha * Mpu, rv - alpha * Mpv
        if np.sqrt((ru ** 2 + rv ** 2).sum()) < tol * b_norm:
            break
        zu, zv = ru / denom, rv / denom
        rz_new = (ru * zu + rv * zv).sum()
        pu, pv = zu + (rz_new / rz) * pu, zv + (rz_new / rz) * pv
        rz = rz_new
    return u, v
