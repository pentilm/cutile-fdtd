"""Non-uniform Yee mesh construction.

Everything here is host-side NumPy in float64, independent of the GPU dtype.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from config import Config


@dataclass
class Mesh:
    Nx: int              # total grid points per direction, PML included
    Ny: int
    dt: float
    dPML: float          # physical thickness of the PML
    ax: float            # extended domain including the PML frame
    bx: float
    ay: float
    by: float
    px: np.ndarray       # node coordinates (Nx,)
    py: np.ndarray       # (Ny,)
    dx: np.ndarray       # interval lengths (Nx-1,)
    dy: np.ndarray       # (Ny-1,)
    xc: np.ndarray       # cell-center coordinates (Nx-1,)
    yc: np.ndarray       # (Ny-1,)
    Nxf: int             # mesh indices of the source line
    Nyf0: int
    Nyf1: int


def _find_cell(p: np.ndarray, v: float) -> int:
    for i in range(len(p) - 2):
        if p[i] <= v < p[i + 1]:
            return i
    return len(p) - 2


def build_mesh(cfg: Config) -> Mesh:
    dt = (cfg.bt - cfg.at) / (cfg.Nt - 1)
    Nx = cfg.Npx + 2 * cfg.nPML
    Ny = cfg.Npy + 2 * cfg.nPML

    px = np.zeros(Nx)
    py = np.zeros(Ny)
    dx = np.zeros(Nx - 1)
    dy = np.zeros(Ny - 1)

    # x direction: three uniform blocks (before / inside / after the
    # metamaterial), the inner one refined by p_co, plus nPML cells per side
    L1 = cfg.xM0 - cfg.apx
    L2 = cfg.xM1 - cfg.xM0
    L3 = cfg.bpx - cfg.xM1
    N1 = int(math.ceil((cfg.Npx - 1) / (L1 + L2 / cfg.p_co + L3) * L1))
    N3 = int(math.ceil((cfg.Npx - 1) / (L1 + L2 / cfg.p_co + L3) * L3))
    N2 = cfg.Npx - 1 - N1 - N3
    dx1, dx2, dx3 = L1 / N1, L2 / N2, L3 / N3

    dPML = cfg.nPML * dx1
    ax, bx = cfg.apx - dPML, cfg.bpx + dPML
    # PML thickness (and hence ay/by) is taken from the x spacing; the two
    # configs are chosen such that dy1 == dx1
    ay, by = cfg.apy - dPML, cfg.bpy + dPML

    px[0] = ax
    for i in range(1, N1 + cfg.nPML + 1):
        px[i] = ax + dx1 * i
        dx[i - 1] = dx1
    for i in range(1, N2 + 1):
        px[i + N1 + cfg.nPML] = cfg.xM0 + dx2 * i
        dx[i + N1 + cfg.nPML - 1] = dx2
    for i in range(1, N3 + cfg.nPML + 1):
        px[i + N1 + N2 + cfg.nPML] = cfg.xM1 + dx3 * i
        dx[i + N1 + N2 + cfg.nPML - 1] = dx3

    # y direction
    L1 = cfg.yM0 - cfg.apy
    L2 = cfg.yM1 - cfg.yM0
    L3 = cfg.bpy - cfg.yM1
    N1 = int(math.ceil((cfg.Npy - 1) / (L1 + L2 / cfg.p_co + L3) * L1))
    N3 = int(math.ceil((cfg.Npy - 1) / (L1 + L2 / cfg.p_co + L3) * L3))
    N2 = cfg.Npy - 1 - N1 - N3
    dy1, dy2, dy3 = L1 / N1, L2 / N2, L3 / N3

    py[0] = ay
    for j in range(1, N1 + cfg.nPML + 1):
        py[j] = ay + dy1 * j
        dy[j - 1] = dy1
    for j in range(1, N2 + 1):
        py[j + N1 + cfg.nPML] = cfg.yM0 + dy2 * j
        dy[j + N1 + cfg.nPML - 1] = dy2
    for j in range(1, N3 + cfg.nPML + 1):
        py[j + N1 + N2 + cfg.nPML] = cfg.yM1 + dy3 * j
        dy[j + N1 + N2 + cfg.nPML - 1] = dy3

    xc = 0.5 * (px[:-1] + px[1:])
    yc = 0.5 * (py[:-1] + py[1:])

    return Mesh(
        Nx=Nx, Ny=Ny, dt=dt, dPML=dPML, ax=ax, bx=bx, ay=ay, by=by,
        px=px, py=py, dx=dx, dy=dy, xc=xc, yc=yc,
        Nxf=_find_cell(px, cfg.xf),
        Nyf0=_find_cell(py, cfg.yf1),
        Nyf1=_find_cell(py, cfg.yf2),
    )
