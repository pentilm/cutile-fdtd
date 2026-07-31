"""Device-side state: fields, 1D coefficient profiles, constants, G arrays.

Everything is derived on the host in float64 (NumPy) and cast to the run
dtype on upload, so float32 runs use correctly rounded coefficients.

Array-shape conventions (row = (1, n) broadcasts along y, col = (m, 1)
broadcasts along x):

  fields            E, J   : (Ny-1, Nx-1)   cell centers  (xc, yc)
                    Hx, Kx : (Ny,   Nx-1)   horiz. edges  (xc, py)
                    Hy, Ky : (Ny-1, Nx  )   vert. edges   (px, yc)

  kernel B operates on rows 1..Ny-2   -> profiles sampled at py[1:Ny-1]
  kernel C operates on cols 1..Nx-2   -> profiles sampled at px[1:Nx-1]
"""
from __future__ import annotations

import numpy as np
import torch

import physics
from config import Config, SIMULATE, VERIFY
from mesh import Mesh

SC_CHUNK = 16384  # per-step scalar table is built in chunks of this many steps


def _torch_dtype(name: str):
    return {"float64": torch.float64, "float32": torch.float32}[name]


class DeviceState:
    def __init__(self, cfg: Config, mesh: Mesh, device: str = "cuda"):
        self.cfg = cfg
        self.mesh = mesh
        self.device = device
        self.dtype = _torch_dtype(cfg.dtype)

        m, c = mesh, cfg
        Nx, Ny, dt = m.Nx, m.Ny, m.dt
        eps0, mu0 = c.eps0, c.mu0

        def row(a):  # (1, n) device tensor
            return self._up(np.asarray(a, dtype=np.float64)[None, :])

        def col(a):  # (m, 1) device tensor
            return self._up(np.asarray(a, dtype=np.float64)[:, None])

        # sigma profiles at the staggered coordinate sets
        sxc = physics.sigma_x(c, m, m.xc)            # sigma_x(xc)   (Nx-1,)
        syc = physics.sigma_y(c, m, m.yc)            # sigma_y(yc)   (Ny-1,)
        syn = physics.sigma_y(c, m, m.py[1:Ny - 1])  # sigma_y(py)   (Ny-2,)
        sxn = physics.sigma_x(c, m, m.px[1:Nx - 1])  # sigma_x(px)   (Nx-2,)

        # ---------------- kernel A (E, J at cell centers) ----------------
        self.invdx = row(1.0 / m.dx)
        self.invdy = col(1.0 / m.dy)
        # cE0 = 1/(eAx + eAy), cE1 = eBx + eBy   (split of the coefficients
        # eps0/dt +- 0.5*eps0*(sx+sy) into x- and y-only halves)
        self.eAx = row(eps0 / (2.0 * dt) + 0.5 * eps0 * sxc)
        self.eAy = col(eps0 / (2.0 * dt) + 0.5 * eps0 * syc)
        self.eBx = row(eps0 / (2.0 * dt) - 0.5 * eps0 * sxc)
        self.eBy = col(eps0 / (2.0 * dt) - 0.5 * eps0 * syc)
        self.sJx = row(eps0 * sxc)   # cJd non-meta = eps0*sx*sy = sJx*syc
        self.syc = col(syc)
        self.mmx = row(physics.meta_x(c, m.xc))
        self.mmy = col(physics.meta_y(c, m.yc))

        # source line (SIMULATE): override E on i == Nxf, Nyf0 < j < Nyf1;
        # the profile is evaluated at py[j]
        mxs = np.zeros(Nx - 1)
        mys = np.zeros(Ny - 1)
        if c.mode == SIMULATE:
            mxs[m.Nxf] = 1.0
            mys[m.Nyf0 + 1:m.Nyf1] = 1.0
        self.mxs = row(mxs)
        self.mys = col(mys)
        self.prof = col(physics.source_profile(c, m, m.py[:Ny - 1]))

        # ---------------- kernel B (Kx, Hx on interior rows) -------------
        self.invdyd = col(2.0 / (m.dy[:-1] + m.dy[1:]))          # (Ny-2,1)
        # cHx0 = 1/(hAx + hAy): denominator mu0/dt - 0.5*mu0*(sx - sy)
        self.hAx = row(mu0 / (2.0 * dt) - 0.5 * mu0 * sxc)
        self.hAy = col(mu0 / (2.0 * dt) + 0.5 * mu0 * syn)
        self.hBx = row(mu0 / (2.0 * dt) + 0.5 * mu0 * sxc)
        self.hBy = col(mu0 / (2.0 * dt) - 0.5 * mu0 * syn)
        self.mmxB = self.mmx
        self.mmyB = col(physics.meta_y(c, m.py[1:Ny - 1]))
        self.ck0x = row(1.0 / (1.0 / dt + 0.5 * sxc))
        self.ck1x = row(1.0 / dt - 0.5 * sxc)
        self.kxda = row(mu0 * sxc * sxc)   # cKxd non-meta = mu0*sx*(sx-sy)
        self.kxdb = row(mu0 * sxc)
        self.syn = col(syn)

        # ---------------- kernel C (Ky, Hy on interior cols) -------------
        self.invdxd = row(2.0 / (m.dx[:-1] + m.dx[1:]))          # (1,Nx-2)
        # cHy0 = 1/(cAx + cAy): denominator mu0/dt + 0.5*mu0*(sx - sy)
        self.cAx = row(mu0 / (2.0 * dt) + 0.5 * mu0 * sxn)
        self.cAy = col(mu0 / (2.0 * dt) - 0.5 * mu0 * syc)
        self.cBx = row(mu0 / (2.0 * dt) - 0.5 * mu0 * sxn)
        self.cBy = col(mu0 / (2.0 * dt) + 0.5 * mu0 * syc)
        self.mmxC = row(physics.meta_x(c, m.px[1:Nx - 1]))
        self.mmyC = self.mmy
        self.ck0y = col(1.0 / (1.0 / dt + 0.5 * syc))
        self.ck1y = col(1.0 / dt - 0.5 * syc)
        self.kyda = col(mu0 * syc * syc)   # cKyd non-meta = -mu0*sy*(sx-sy)
        self.kydb = col(mu0 * syc)
        self.sxn = row(sxn)

        # ---------------- scalar constants table -------------------------
        self.CONST = self._up(np.array([[
            dt,                              # 0: cJ0 outside metamaterial
            1.0 / dt,                        # 1: cJ1 outside
            1.0 / (1.0 / dt + 0.5 * c.ge),   # 2: cJ0 in metamaterial
            1.0 / dt - 0.5 * c.ge,           # 3: cJ1 in metamaterial
            eps0 * c.wpe * c.wpe,            # 4: cJd in metamaterial
            1.0 / (1.0 / dt + 0.5 * c.gm),   # 5: cKx0/cKy0 in metamaterial
            1.0 / dt - 0.5 * c.gm,           # 6: cKx1/cKy1 in metamaterial
            mu0 * c.wpm * c.wpm,             # 7: cKxd/cKyd in metamaterial
        ]]))
        # per-step scalars, refreshed from the chunked table each step
        self.STEP = torch.zeros((1, 4), dtype=self.dtype, device=device)

        # ---------------- VERIFY-only arrays ------------------------------
        dummy = torch.zeros((1, 1), dtype=self.dtype, device=device)
        if c.mode == VERIFY:
            self.G3 = self._up_padded(physics.g3_spatial(c, m, m.xc, m.yc))
            self.G4 = self._up_padded(physics.g4_spatial(c, m, m.xc, m.yc))
            self.G5 = self._up_padded(
                physics.g5_spatial(c, m, m.xc, m.py[1:Ny - 1]))
            self.G1 = self._up_padded(
                physics.g1_spatial(c, m, m.xc, m.py[1:Ny - 1]))
            self.G6 = self._up_padded(
                physics.g6_spatial(c, m, m.px[1:Nx - 1], m.yc))
            self.G2 = self._up_padded(
                physics.g2_spatial(c, m, m.px[1:Nx - 1], m.yc))
            # boundary spatial factors sin(x+y) on the four outer edges
            self.bHx0 = self._up(np.sin(m.xc + m.py[0]))
            self.bHx1 = self._up(np.sin(m.xc + m.py[Ny - 1]))
            self.bHy0 = self._up(np.sin(m.px[0] + m.yc))
            self.bHy1 = self._up(np.sin(m.px[Nx - 1] + m.yc))
        else:
            self.G1 = self.G2 = self.G3 = self.G4 = self.G5 = self.G6 = dummy

        # precomputed divide coefficients (PRE=1 variant); built lazily
        self.cE0_2d = dummy
        self.cHx0_2d = dummy
        self.cHy0_2d = dummy
        self._pre_built = False

        # ---------------- fields: two time layers each --------------------
        # Rows are padded so every row starts on a 256-byte boundary: the
        # tile loads/stores then fetch whole DRAM sectors instead of
        # straddling two at each tile-row edge. Only the (ny, nx) view is
        # ever handed out, so the numerics are untouched by the padding.
        def field(ny, nx):
            return [self._alloc_padded(ny, nx) for _ in range(2)]

        self.E = field(Ny - 1, Nx - 1)
        self.J = field(Ny - 1, Nx - 1)
        self.Hx = field(Ny, Nx - 1)
        self.Kx = field(Ny, Nx - 1)
        self.Hy = field(Ny - 1, Nx)
        self.Ky = field(Ny - 1, Nx)

        if c.mode == VERIFY:
            self._set_initial_values()

        # chunked per-step scalar table
        self._sc_base = -1
        self._sc_dev = None

    # ------------------------------------------------------------------
    def _up(self, a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a)).to(
            device=self.device, dtype=self.dtype)

    def _alloc_padded(self, ny: int, nx: int) -> torch.Tensor:
        """Zeroed (ny, nx) view of a buffer whose row stride is padded up to
        a multiple of 256 bytes (32 fp64 / 64 fp32 elements)."""
        q = 256 // self.dtype.itemsize
        buf = torch.zeros((ny, (nx + q - 1) // q * q),
                          dtype=self.dtype, device=self.device)
        return buf[:, :nx]

    def _up_padded(self, a: np.ndarray) -> torch.Tensor:
        """Upload a 2D array into a row-padded buffer (see _alloc_padded)."""
        t = self._alloc_padded(a.shape[0], a.shape[1])
        t.copy_(self._up(a))
        return t

    def build_precomputed(self):
        """Allocate the 2D divide-coefficient arrays used by PRE=1."""
        if self._pre_built:
            return
        c, m = self.cfg, self.mesh
        Nx, Ny, dt = m.Nx, m.Ny, m.dt
        sxc = physics.sigma_x(c, m, m.xc)[None, :]
        syc = physics.sigma_y(c, m, m.yc)[:, None]
        syn = physics.sigma_y(c, m, m.py[1:Ny - 1])[:, None]
        sxn = physics.sigma_x(c, m, m.px[1:Nx - 1])[None, :]
        self.cE0_2d = self._up_padded(
            1.0 / (c.eps0 / dt + 0.5 * c.eps0 * (sxc + syc)))
        self.cHx0_2d = self._up_padded(
            1.0 / (c.mu0 / dt - 0.5 * c.mu0 * (sxc - syn)))
        self.cHy0_2d = self._up_padded(
            1.0 / (c.mu0 / dt + 0.5 * c.mu0 * (sxn - syc)))
        self._pre_built = True

    def _set_initial_values(self):
        """VERIFY: start from the exact solution, respecting the temporal
        staggering of the leapfrog scheme."""
        c, m = self.cfg, self.mesh
        t0, dth = c.at, 0.5 * m.dt
        e0 = np.exp(t0)
        eh = np.exp(t0 + dth)

        s_cc = physics.sol_spatial(m.xc, m.yc)       # (Ny-1, Nx-1)
        s_hx = physics.sol_spatial(m.xc, m.py)       # (Ny,   Nx-1)
        s_hy = physics.sol_spatial(m.px, m.yc)       # (Ny-1, Nx  )

        self.E[0].copy_(self._up(e0 * s_cc))
        self.J[0].copy_(self._up(eh * s_cc))
        self.Hx[0].copy_(self._up(eh * s_hx))
        self.Kx[0].copy_(self._up(e0 * s_hx))
        self.Hy[0].copy_(self._up(eh * s_hy))
        self.Ky[0].copy_(self._up(e0 * s_hy))

    # ------------------------------------------------------------------
    # per-step scalar table: rows k <-> global step it = base + k, columns
    # [exp(t-dt/2), exp(t), exp(t+dt/2), source amplitude]
    # ------------------------------------------------------------------
    def step_scalars(self, it: int) -> torch.Tensor:
        if self._sc_dev is None or not (
                self._sc_base <= it < self._sc_base + self._sc_dev.shape[0]):
            self._refresh_chunk(it)
        return self._sc_dev[it - self._sc_base]

    def _refresh_chunk(self, it0: int):
        c, m = self.cfg, self.mesh
        n = min(SC_CHUNK, c.Nt - it0)
        its = np.arange(it0, it0 + n, dtype=np.float64)
        t = c.at + its * m.dt
        sc = np.zeros((n, 4))
        if c.mode == VERIFY:
            sc[:, 0] = np.exp(t - 0.5 * m.dt)
            sc[:, 1] = np.exp(t)
            sc[:, 2] = np.exp(t + 0.5 * m.dt)
        else:
            sc[:, 3] = physics.source_envelope(c, t)
        self._sc_dev = self._up(sc)
        self._sc_base = it0
