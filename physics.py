"""Materials, PML profile, source and manufactured solution.

Vectorized NumPy (float64). These functions are only used at setup time on
the host; the GPU kernels consume precomputed arrays.

Manufactured-solution separability: every field equals exp(t)*sin(x+y) and
every right-hand side factors as g_i(x,y,t) = exp(t) * G_i(x,y). The G_i
spatial factors below are precomputed as 2D arrays once; the time loop only
supplies exp(...) scalars.
"""
from __future__ import annotations

import numpy as np

from config import Config
from mesh import Mesh


# ---------------------------------------------------------------------------
# PML sigma profiles (quartic, zero inside the physical domain)
# ---------------------------------------------------------------------------

def sigma_x(cfg: Config, mesh: Mesh, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sm = -np.log(cfg.refl) * 5.0 * cfg.cv / (2.0 * mesh.dPML)
    s = np.zeros_like(x)
    hi = x >= cfg.bpx
    lo = x <= cfg.apx
    s[hi] = sm * ((x[hi] - cfg.bpx) / mesh.dPML) ** 4
    s[lo] = sm * (np.abs((x[lo] - cfg.apx) / mesh.dPML)) ** 4
    return s


def sigma_y(cfg: Config, mesh: Mesh, y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    sm = -np.log(cfg.refl) * 5.0 * cfg.cv / (2.0 * mesh.dPML)
    s = np.zeros_like(y)
    hi = y >= cfg.bpy
    lo = y <= cfg.apy
    s[hi] = sm * ((y[hi] - cfg.bpy) / mesh.dPML) ** 4
    s[lo] = sm * (np.abs((y[lo] - cfg.apy) / mesh.dPML)) ** 4
    return s


# ---------------------------------------------------------------------------
# Region indicators (1D). The region test uses strict inequalities; the
# metamaterial test factorizes as in_meta(x,y) = meta_x(x) * meta_y(y).
# ---------------------------------------------------------------------------

def meta_x(cfg: Config, x: np.ndarray) -> np.ndarray:
    return ((x > cfg.xM0) & (x < cfg.xM1)).astype(np.float64)


def meta_y(cfg: Config, y: np.ndarray) -> np.ndarray:
    return ((y > cfg.yM0) & (y < cfg.yM1)).astype(np.float64)


# ---------------------------------------------------------------------------
# Source: time envelope tm(t) (quintic ramp / hold / ramp) and spatial
# Gaussian profile sp(y); SourceValue(y,t) = tm(t) * sp(y).
# ---------------------------------------------------------------------------

def source_envelope(cfg: Config, t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    Tp = 1.0 / cfg.src_f0
    w0 = 2.0 * np.pi * cfg.src_f0
    x1 = t / cfg.src_m / Tp
    x2 = (t - (cfg.src_m + cfg.src_k) * Tp) / cfg.src_m / Tp
    r1 = 10 * x1**3 - 15 * x1**4 + 6 * x1**5
    r2 = 1 - (10 * x2**3 - 15 * x2**4 + 6 * x2**5)
    s = np.sin(w0 * t)
    tm = np.zeros_like(t)
    m1 = (0 < t) & (t < cfg.src_m * Tp)
    m2 = (cfg.src_m * Tp < t) & (t < (cfg.src_m + cfg.src_k) * Tp)
    m3 = (((cfg.src_m + cfg.src_k) * Tp < t)
          & (t < (2 * cfg.src_m + cfg.src_k) * Tp))
    tm[m1] = (r1 * s)[m1]
    tm[m2] = s[m2]
    tm[m3] = (r2 * s)[m3]
    return tm


def source_profile(cfg: Config, mesh: Mesh, y: np.ndarray) -> np.ndarray:
    dx0 = mesh.dx[0]
    return np.exp(-((y - 0.032) ** 2) / 250.0 / dx0 / dx0)


# ---------------------------------------------------------------------------
# Auxiliary-ODE coefficients on 2D meshgrids (used for the G_i factors and
# for optional precomputed-coefficient arrays). x is a row (1,n), y a column
# (m,1); results broadcast to (m,n).
# ---------------------------------------------------------------------------

def _fields_2d(cfg: Config, mesh: Mesh, x: np.ndarray, y: np.ndarray):
    sx = sigma_x(cfg, mesh, x)[None, :]
    sy = sigma_y(cfg, mesh, y)[:, None]
    im = meta_x(cfg, x)[None, :] * meta_y(cfg, y)[:, None]  # 1 in metamaterial
    return sx, sy, im


def p_je(cfg, sx, sy, im):
    return np.where(im > 0.5, cfg.wpe * cfg.wpe, sx * sy)


def p_j(cfg, im):
    return np.where(im > 0.5, cfg.ge, 0.0)


def p_kx_hx(cfg, sx, sy, im):
    return np.where(im > 0.5, cfg.wpm * cfg.wpm, sx * (sx - sy))


def p_kx(cfg, sx, im):
    return np.where(im > 0.5, cfg.gm, sx)


def p_ky_hy(cfg, sx, sy, im):
    return np.where(im > 0.5, cfg.wpm * cfg.wpm, -sy * (sx - sy))


def p_ky(cfg, sy, im):
    return np.where(im > 0.5, cfg.gm, sy)


# ---------------------------------------------------------------------------
# Manufactured solution spatial factor S(x,y) = sin(x+y) and the G_i(x,y)
# spatial factors of the right-hand sides g_i = exp(t) * G_i.
# ---------------------------------------------------------------------------

def sol_spatial(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """sin(x+y) on the (y, x) meshgrid; x (n,), y (m,) -> (m, n)."""
    return np.sin(x[None, :] + y[:, None])


def g1_spatial(cfg: Config, mesh: Mesh, x, y):
    sx, sy, _ = _fields_2d(cfg, mesh, x, y)
    sin = sol_spatial(x, y)
    cos = np.cos(x[None, :] + y[:, None])
    return -((-1.0 + (sx - sy - 1.0) * cfg.mu0) * sin - cos)


def g2_spatial(cfg: Config, mesh: Mesh, x, y):
    sx, sy, _ = _fields_2d(cfg, mesh, x, y)
    sin = sol_spatial(x, y)
    cos = np.cos(x[None, :] + y[:, None])
    return (1.0 + (sx - sy + 1.0) * cfg.mu0) * sin - cos


def g3_spatial(cfg: Config, mesh: Mesh, x, y):
    sx, sy, _ = _fields_2d(cfg, mesh, x, y)
    sin = sol_spatial(x, y)
    return sin * (1.0 + (sx + sy + 1.0) * cfg.eps0)


def g4_spatial(cfg: Config, mesh: Mesh, x, y):
    sx, sy, im = _fields_2d(cfg, mesh, x, y)
    sin = sol_spatial(x, y)
    return -sin * (cfg.eps0 * p_je(cfg, sx, sy, im) - p_j(cfg, im) - 1.0)


def g5_spatial(cfg: Config, mesh: Mesh, x, y):
    sx, sy, im = _fields_2d(cfg, mesh, x, y)
    sin = sol_spatial(x, y)
    return -sin * (cfg.mu0 * p_kx_hx(cfg, sx, sy, im) - p_kx(cfg, sx, im) - 1.0)


def g6_spatial(cfg: Config, mesh: Mesh, x, y):
    sx, sy, im = _fields_2d(cfg, mesh, x, y)
    sin = sol_spatial(x, y)
    return -sin * (cfg.mu0 * p_ky_hy(cfg, sx, sy, im) - p_ky(cfg, sy, im) - 1.0)
