r"""Exact FP64 Tangent-Space Linear Algebra & Budget-Optimal Surrogate Solver (Paper 4 Route A).

Solves in exact FP64:
  1. Unconstrained minimum-norm tangent surrogate:
       X_* = argmin_{X in T} ||X||_F  subject to  X in argmin_{X in T} ||X H - Y||_F^2
     with exact SVD energy decomposition:
       ||X_*||_F^2 = ||P_U Y H^+||_F^2 + sum_i ||(I - P_U) Y r_i||_2^2 / sigma_i(Z)^2
  2. Budget-optimal constrained tangent surrogate (strictly convex QCQP on T):
       X_B(R) = argmin_{X in T, ||X||_F <= R} ||X H - Y||_F^2
     Solved via orthogonal block decomposition X = U0 A + B_perp V0^T (U0^T B_perp = 0)
     and exact bisection on the single Lagrange multiplier mu >= 0, with full KKT certification:
       - Tangent membership: ||X_B - P_T(X_B)||_F / ||X_B||_F < 1e-12
       - Primal feasibility: ||X_B||_F <= R + 1e-12
       - Dual feasibility: mu >= 0
       - Complementary slackness: mu * max(0, R - ||X_B||_F) == 0
       - KKT stationarity: ||P_T((X_B H - Y) H^T + mu X_B)||_F / max(1, ||P_T(Y H^T)||_F) < 1e-11
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def project_tangent_fp64(X: np.ndarray, U0: np.ndarray, V0: np.ndarray) -> np.ndarray:
    """Exact orthogonal projection onto T = {U0 A + B V0^T}."""
    u = U0.T @ X
    return (U0 @ u) + ((X @ V0) @ V0.T) - (U0 @ (u @ V0) @ V0.T)


@dataclass
class TangentBudgetSolution:
    X: np.ndarray
    mu: float
    fro_norm: float
    budget_R: float
    fit_residual_fro: float
    fit_residual_rel: float
    tangent_rel_err: float
    kkt_stationarity_rel_err: float
    complementary_slackness: float
    active_budget: bool


def solve_unconstrained_tangent_fp64(
    H: np.ndarray,
    Y: np.ndarray,
    U0: np.ndarray,
    V0: np.ndarray,
    rcond: float = 1e-12,
) -> Dict[str, object]:
    """Exact minimum-norm least-squares tangent solution X_* + SVD energy spectrum."""
    H = np.asarray(H, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    U0 = np.asarray(U0, dtype=np.float64)
    V0 = np.asarray(V0, dtype=np.float64)

    Y1 = U0.T @ Y                 # (r, k)
    Y2 = Y - U0 @ Y1              # (m, k), strictly orthogonal to U0
    Z = V0.T @ H                  # (r, k)

    # SVD of H and Z (thin)
    Qh, sh, Wht = np.linalg.svd(H, full_matrices=False)
    Lz, sz, Rzt = np.linalg.svd(Z, full_matrices=False)

    sh_tol = rcond * (sh[0] if len(sh) else 1.0)
    sz_tol = rcond * (sz[0] if len(sz) else 1.0)
    mask_h = sh > sh_tol
    mask_z = sz > sz_tol

    # A_* = Y1 H^+ , B_perp_* = Y2 Z^+
    inv_sh = np.where(mask_h, 1.0 / np.where(mask_h, sh, 1.0), 0.0)
    inv_sz = np.where(mask_z, 1.0 / np.where(mask_z, sz, 1.0), 0.0)

    A_star = (Y1 @ Wht.T) * inv_sh[None, :] @ Qh.T
    B_star = (Y2 @ Rzt.T) * inv_sz[None, :] @ Lz.T
    X_star = (U0 @ A_star) + (B_star @ V0.T)

    # Exact energy decomposition: ||X_*||_F^2 = ||A_*||_F^2 + sum_i ||Y2 r_i||^2 / sigma_i(Z)^2
    y2_proj_r = Y2 @ Rzt.T  # (m, p_z)
    num_z_sq = np.sum(y2_proj_r ** 2, axis=0)
    mode_energy_z = np.where(mask_z, num_z_sq / np.where(mask_z, sz ** 2, 1.0), 0.0)
    a_norm_sq = float(np.sum(A_star ** 2))
    b_norm_sq = float(np.sum(B_star ** 2))
    x_norm_sq = float(np.sum(X_star ** 2))
    decomp_rel_err = abs(x_norm_sq - (a_norm_sq + float(np.sum(mode_energy_z)))) / max(1e-30, x_norm_sq)

    res_mat = X_star @ H - Y
    y_fro = float(np.linalg.norm(Y, ord="fro"))
    res_fro = float(np.linalg.norm(res_mat, ord="fro"))
    tan_err = float(np.linalg.norm(X_star - project_tangent_fp64(X_star, U0, V0), ord="fro")) / max(1e-30, float(np.linalg.norm(X_star, ord="fro")))

    return {
        "X_star": X_star,
        "fro_norm": float(np.sqrt(x_norm_sq)),
        "a_norm_sq": a_norm_sq,
        "b_norm_sq": b_norm_sq,
        "decomp_rel_err": decomp_rel_err,
        "z_rank": int(np.sum(mask_z)),
        "h_rank": int(np.sum(mask_h)),
        "z_singular_values": [float(x) for x in sz],
        "z_cond": float(sz[0] / sz[-1]) if (len(sz) > 0 and sz[-1] > 1e-15) else float("inf"),
        "z_mode_num_sq": [float(x) for x in num_z_sq],
        "z_mode_energy": [float(x) for x in mode_energy_z],
        "fit_residual_fro": res_fro,
        "fit_residual_rel": res_fro / max(1e-30, y_fro),
        "tangent_rel_err": tan_err,
    }


def solve_budget_optimal_tangent_fp64(
    H: np.ndarray,
    Y: np.ndarray,
    U0: np.ndarray,
    V0: np.ndarray,
    budget_R: float,
    rcond: float = 1e-12,
    tol_rel: float = 1e-13,
) -> TangentBudgetSolution:
    """Exact convex solver for min_{X in T, ||X||_F <= R} ||X H - Y||_F^2."""
    H = np.asarray(H, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    U0 = np.asarray(U0, dtype=np.float64)
    V0 = np.asarray(V0, dtype=np.float64)
    R = float(budget_R)
    assert R >= 0.0

    Y1 = U0.T @ Y
    Y2 = Y - U0 @ Y1
    Z = V0.T @ H

    Qh, sh, Wht = np.linalg.svd(H, full_matrices=False)
    Lz, sz, Rzt = np.linalg.svd(Z, full_matrices=False)

    sh_tol = rcond * (sh[0] if len(sh) else 1.0)
    sz_tol = rcond * (sz[0] if len(sz) else 1.0)
    mask_h = sh > sh_tol
    mask_z = sz > sz_tol

    sh_eff = np.where(mask_h, sh, 0.0)
    sz_eff = np.where(mask_z, sz, 0.0)

    Y1_W = Y1 @ Wht.T  # (r, p_h)
    Y2_R = Y2 @ Rzt.T  # (m, p_z)
    c_h = np.sum(Y1_W ** 2, axis=0)
    d_z = np.sum(Y2_R ** 2, axis=0)

    def norm_sq_at(mu: float) -> float:
        if mu == 0.0:
            t_h = float(np.sum(np.where(mask_h, c_h / np.where(mask_h, sh_eff ** 2, 1.0), 0.0)))
            t_z = float(np.sum(np.where(mask_z, d_z / np.where(mask_z, sz_eff ** 2, 1.0), 0.0)))
            return t_h + t_z
        t_h = float(np.sum((sh_eff ** 2) * c_h / ((sh_eff ** 2 + mu) ** 2)))
        t_z = float(np.sum((sz_eff ** 2) * d_z / ((sz_eff ** 2 + mu) ** 2)))
        return t_h + t_z

    R2 = R * R
    n0_sq = norm_sq_at(0.0)

    if R == 0.0:
        X = np.zeros((U0.shape[0], V0.shape[0]), dtype=np.float64)
        mu_star = float("inf")
        active = True
    elif n0_sq <= R2 * (1.0 + 1e-14):
        mu_star = 0.0
        active = False
        inv_sh = np.where(mask_h, 1.0 / np.where(mask_h, sh_eff, 1.0), 0.0)
        inv_sz = np.where(mask_z, 1.0 / np.where(mask_z, sz_eff, 1.0), 0.0)
        A = (Y1_W * inv_sh[None, :]) @ Qh.T
        B = (Y2_R * inv_sz[None, :]) @ Lz.T
        X = (U0 @ A) + (B @ V0.T)
    else:
        active = True
        # Bracket mu in (lo, hi) with norm_sq(lo) > R2 >= norm_sq(hi)
        s_scale = max(float(sh[0] ** 2) if len(sh) else 1.0, float(sz[0] ** 2) if len(sz) else 1.0, 1e-30)
        lo = 0.0
        hi = max(1e-12, s_scale)
        while norm_sq_at(hi) > R2:
            lo = hi
            hi *= 4.0
            if hi > 1e300:
                break
        if lo == 0.0:
            # Find positive lower bracket using geometric descent so log-bisection is super accurate
            lo = hi
            while lo > 1e-300 and norm_sq_at(lo) <= R2:
                hi = lo
                lo *= 0.25
        # Bisect in log-space if lo > 0, else linear
        for _ in range(140):
            if lo > 0.0:
                mid = float(np.sqrt(lo * hi))
            else:
                mid = 0.5 * (lo + hi)
            val = norm_sq_at(mid)
            if val > R2:
                lo = mid
            else:
                hi = mid
            if abs(np.sqrt(val) - R) <= tol_rel * max(1.0, R) and (hi - lo) <= tol_rel * max(1e-30, hi):
                break
        mu_star = hi  # guarantees ||X||_F <= R
        f_h = sh_eff / (sh_eff ** 2 + mu_star)
        f_z = sz_eff / (sz_eff ** 2 + mu_star)
        A = (Y1_W * f_h[None, :]) @ Qh.T
        B = (Y2_R * f_z[None, :]) @ Lz.T
        X = (U0 @ A) + (B @ V0.T)

    fro = float(np.linalg.norm(X, ord="fro"))
    res_mat = X @ H - Y
    y_fro = float(np.linalg.norm(Y, ord="fro"))
    res_fro = float(np.linalg.norm(res_mat, ord="fro"))
    tan_err = float(np.linalg.norm(X - project_tangent_fp64(X, U0, V0), ord="fro")) / max(1e-30, fro)

    if R == 0.0:
        kkt_rel = 0.0
        comp_slack = 0.0
    else:
        grad_T = project_tangent_fp64(res_mat @ H.T + mu_star * X, U0, V0)
        denom = max(1.0, float(np.linalg.norm(project_tangent_fp64(Y @ H.T, U0, V0), ord="fro")))
        kkt_rel = float(np.linalg.norm(grad_T, ord="fro")) / denom
        comp_slack = abs(mu_star * (fro - R)) if active else 0.0

    return TangentBudgetSolution(
        X=X,
        mu=float(mu_star),
        fro_norm=fro,
        budget_R=R,
        fit_residual_fro=res_fro,
        fit_residual_rel=res_fro / max(1e-30, y_fro),
        tangent_rel_err=tan_err,
        kkt_stationarity_rel_err=kkt_rel,
        complementary_slackness=comp_slack,
        active_budget=active,
    )
