"""Time-marching driver for the cuTile FDTD solver.

Per time step exactly three cuTile kernels are launched (A: E+J,
B: Kx+Hx, C: Ky+Hy) on one CUDA stream; stream order enforces the
data dependency A -> {B, C}. Double buffering swaps tensor references,
never copies. In VERIFY mode the outer boundary rows/columns are then
refreshed with the exact solution via eight tiny torch ops (the kernels
only write interior points).
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import cuda.tile as ct

import physics
import vtk_io
from config import Config, SIMULATE, VERIFY
from device import DeviceState
from kernels import KERNELS, PLANS, kernel_with_hints
from mesh import Mesh, build_mesh


@dataclass
class LaunchCfg:
    ty: int = 16
    tx: int = 64
    occupancy: int | None = None
    pre: int = 0  # 1 = load precomputed 2D divide coefficients
    ncta: int | None = None  # CGA cluster size hint (Blackwell), None/1 = off


DEFAULT_LAUNCH = {
    "ej": LaunchCfg(),
    "kxhx": LaunchCfg(),
    "kyhy": LaunchCfg(),
    "kh": LaunchCfg(),
}

DEFAULT_PLAN = "split"  # the autotuner picks "fused" where it measures faster


class Solver:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mesh: Mesh = build_mesh(cfg)
        self.dev = DeviceState(cfg, self.mesh)
        self.stream = torch.cuda.current_stream()
        self.launch_cfg = {k: LaunchCfg(v.ty, v.tx, v.occupancy, v.pre,
                                        v.ncta)
                           for k, v in DEFAULT_LAUNCH.items()}
        self.plan = DEFAULT_PLAN
        self.snapshots: list[tuple[float, str]] = []
        self._snap_writer: vtk_io.AsyncSnapshotWriter | None = None

    # ------------------------------------------------------------------
    # kernel argument assembly
    # ------------------------------------------------------------------
    def out_shape(self, name: str) -> tuple[int, int]:
        Nx, Ny = self.mesh.Nx, self.mesh.Ny
        return {
            "ej": (Ny - 1, Nx - 1),
            "kxhx": (Ny - 2, Nx - 1),
            "kyhy": (Ny - 1, Nx - 2),
            "kh": (Ny - 1, Nx - 1),   # union of the kxhx and kyhy ranges
        }[name]

    def kernel_args(self, name: str, cur: dict, prv: dict, lc: LaunchCfg):
        d, cfg = self.dev, self.cfg
        mode = cfg.mode
        if name == "ej":
            return (
                cur["E"], cur["J"], prv["E"], prv["J"],
                prv["Hy"][:, :-1], prv["Hy"][:, 1:],
                prv["Hx"][:-1, :], prv["Hx"][1:, :],
                d.invdx, d.invdy, d.eAx, d.eAy, d.eBx, d.eBy,
                d.sJx, d.syc, d.mmx, d.mmy, d.mxs, d.mys, d.prof,
                d.G3, d.G4, d.cE0_2d, d.CONST, d.STEP,
                mode, lc.pre, lc.ty, lc.tx)
        if name == "kxhx":
            return (
                cur["Hx"][1:-1, :], cur["Kx"][1:-1, :],
                prv["Hx"][1:-1, :], prv["Kx"][1:-1, :],
                cur["E"][1:, :], cur["E"][:-1, :],
                d.invdyd, d.hAx, d.hAy, d.hBx, d.hBy,
                d.mmxB, d.mmyB, d.ck0x, d.ck1x, d.kxda, d.kxdb, d.syn,
                d.G5, d.G1, d.cHx0_2d, d.CONST, d.STEP,
                mode, lc.pre, lc.ty, lc.tx)
        if name == "kyhy":
            return (
                cur["Hy"][:, 1:-1], cur["Ky"][:, 1:-1],
                prv["Hy"][:, 1:-1], prv["Ky"][:, 1:-1],
                cur["E"][:, 1:], cur["E"][:, :-1],
                d.invdxd, d.cAx, d.cAy, d.cBx, d.cBy,
                d.mmxC, d.mmyC, d.ck0y, d.ck1y, d.kyda, d.kydb, d.sxn,
                d.G6, d.G2, d.cHy0_2d, d.CONST, d.STEP,
                mode, lc.pre, lc.ty, lc.tx)
        if name == "kh":  # fused B+C: kxhx args + kyhy args + tail
            return (
                cur["Hx"][1:-1, :], cur["Kx"][1:-1, :],
                prv["Hx"][1:-1, :], prv["Kx"][1:-1, :],
                cur["E"][1:, :], cur["E"][:-1, :],
                d.invdyd, d.hAx, d.hAy, d.hBx, d.hBy,
                d.mmxB, d.mmyB, d.ck0x, d.ck1x, d.kxda, d.kxdb, d.syn,
                d.G5, d.G1, d.cHx0_2d,
                cur["Hy"][:, 1:-1], cur["Ky"][:, 1:-1],
                prv["Hy"][:, 1:-1], prv["Ky"][:, 1:-1],
                cur["E"][:, 1:], cur["E"][:, :-1],
                d.invdxd, d.cAx, d.cAy, d.cBx, d.cBy,
                d.mmxC, d.mmyC, d.ck0y, d.ck1y, d.kyda, d.kydb, d.sxn,
                d.G6, d.G2, d.cHy0_2d, d.CONST, d.STEP,
                mode, lc.pre, lc.ty, lc.tx)
        raise KeyError(name)

    def _bufs(self, idx: int) -> dict:
        d = self.dev
        return {"E": d.E[idx], "J": d.J[idx], "Hx": d.Hx[idx],
                "Kx": d.Kx[idx], "Hy": d.Hy[idx], "Ky": d.Ky[idx]}

    def _grid(self, name: str, lc: LaunchCfg):
        rows, cols = self.out_shape(name)
        return (ct.cdiv(rows, lc.ty), ct.cdiv(cols, lc.tx), 1)

    def _prepare_step_args(self):
        """Prebuild grids and argument tuples for both buffer parities."""
        self._step_args = []
        for par in (0, 1):
            cur, prv = self._bufs(par), self._bufs(1 - par)
            per_kernel = []
            for name in PLANS[self.plan]:
                lc = self.launch_cfg[name]
                if lc.pre:
                    self.dev.build_precomputed()
                per_kernel.append((
                    kernel_with_hints(name, lc.occupancy, lc.ncta),
                    self._grid(name, lc),
                    self.kernel_args(name, cur, prv, lc)))
            self._step_args.append(per_kernel)

    # ------------------------------------------------------------------
    # one leapfrog step: it = 1 .. Nt-1, fields written into parity it & 1
    # ------------------------------------------------------------------
    def step(self, it: int):
        d = self.dev
        d.STEP.copy_(d.step_scalars(it).reshape(1, 4))
        for kern, grid, args in self._step_args[it & 1]:
            ct.launch(self.stream, grid, kern, args)
        if self.cfg.mode == VERIFY:
            self._set_boundary(it)

    def _set_boundary(self, it: int):
        """VERIFY: exact solution on the outer Hx/Kx rows and Hy/Ky columns.
        Values enter the stencils at the next step through the swapped
        'prev' layer."""
        d = self.dev
        cur = self._bufs(it & 1)
        sc = d.step_scalars(it)
        e_full, e_half = sc[1], sc[2]   # exp(t), exp(t + dt/2)
        torch.mul(d.bHx0, e_half, out=cur["Hx"][0, :])
        torch.mul(d.bHx1, e_half, out=cur["Hx"][-1, :])
        torch.mul(d.bHx0, e_full, out=cur["Kx"][0, :])
        torch.mul(d.bHx1, e_full, out=cur["Kx"][-1, :])
        torch.mul(d.bHy0, e_half, out=cur["Hy"][:, 0])
        torch.mul(d.bHy1, e_half, out=cur["Hy"][:, -1])
        torch.mul(d.bHy0, e_full, out=cur["Ky"][:, 0])
        torch.mul(d.bHy1, e_full, out=cur["Ky"][:, -1])

    # ------------------------------------------------------------------
    def run(self):
        cfg, m = self.cfg, self.mesh
        self._print_header()

        if cfg.mode == SIMULATE and cfg.lapse > 0:
            frames = cfg.Nt // cfg.lapse + 1
            frame_mb = ((cfg.Npx - 1) * (cfg.Npy - 1) * 8
                        * (1.6 if cfg.vtk == "ascii" else 1.0) / 1e6)
            print(f"snapshots: {frames} frames every {cfg.lapse} steps, "
                  f"~{frames * frame_mb / 1e3:.1f} GB total ({cfg.vtk} vtk); "
                  f"raise --lapse to reduce")
            os.makedirs(cfg.out_dir, exist_ok=True)
            self._write_snapshot(0)

        import tuning
        if cfg.tune:
            tuning.autotune(self)
        else:
            tuning.apply_cached(self)
        self._prepare_step_args()

        # console output is expensive (~10 ms/line on Windows); cap the
        # progress lines at ~50 per run so printing never limits the loop
        prog = max(100, (cfg.Nt - 1) // 50)
        t0 = time.perf_counter()
        for it in range(1, cfg.Nt):
            self.step(it)
            if cfg.mode == SIMULATE and cfg.lapse > 0 and it % cfg.lapse == 0:
                self._write_snapshot(it)
            if it % prog == 0 and not cfg.quiet:
                print(f"time step {it} / {cfg.Nt - 1}")
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        if cfg.mode == VERIFY:
            self._report_errors()
        elif cfg.lapse > 0:
            if self._snap_writer is not None:
                self._snap_writer.close()
            vtk_io.write_pvd(cfg.out_dir, self.snapshots)
            print(f"wrote {len(self.snapshots)} frames; open "
                  f"{cfg.out_dir}/E.pvd in ParaView to play the animation")
        print(f"time loop: {elapsed:.3f} s "
              f"({(cfg.Nt - 1) / max(elapsed, 1e-12):.1f} steps/s)")
        print("done!")

    def run_bench(self, warmup: int = 20):
        """Timing loop without any I/O; reports steps/s and the effective
        DRAM bandwidth of the analytic traffic model."""
        cfg = self.cfg
        self._print_header()
        import tuning
        if cfg.tune:
            tuning.autotune(self)
        else:
            tuning.apply_cached(self)
        self._prepare_step_args()

        nsteps = cfg.Nt - 1
        warmup = min(warmup, max(nsteps - 1, 1))
        for it in range(1, warmup + 1):
            self.step(it)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for it in range(warmup + 1, cfg.Nt):
            self.step(it)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        timed = nsteps - warmup

        bytes_per_step = self._traffic_model()
        rate = timed / elapsed
        gbs = bytes_per_step * rate / 1e9
        npts = (self.mesh.Nx - 1) * (self.mesh.Ny - 1)
        print(f"bench: {timed} steps in {elapsed:.3f} s -> {rate:.1f} steps/s, "
              f"{npts * rate / 1e9:.2f} Gcell-updates/s")
        print(f"field traffic model: {bytes_per_step / 1e6:.1f} MB/step "
              f"-> effective bandwidth {gbs:.0f} GB/s")
        return rate, gbs

    def _traffic_model(self) -> int:
        """Unique field bytes moved per step (loads + stores), ignoring the
        cached 1D profile arrays; the metric nsys/ncu DRAM numbers are
        compared against."""
        m = self.mesh
        es = 8 if self.cfg.dtype == "float64" else 4
        nyc, nxc, Nx, Ny = m.Ny - 1, m.Nx - 1, m.Nx, m.Ny
        a = 4 * nyc * nxc + nyc * Nx + Ny * nxc      # E,J rw + Hy,Hx reads
        if self.plan == "fused":
            bc = (4 * (Ny - 2) * nxc + 4 * nyc * (Nx - 2)
                  + nyc * nxc)                       # Hx,Kx,Hy,Ky rw + E once
        else:
            b = 4 * (Ny - 2) * nxc + nyc * nxc       # Hx,Kx rw + E read
            c = 4 * nyc * (Nx - 2) + nyc * nxc       # Hy,Ky rw + E read
            bc = b + c
        extra = 0
        pre_shapes = {"ej": (nyc, nxc), "kxhx": (Ny - 2, nxc),
                      "kyhy": (nyc, Nx - 2)}
        for name in PLANS[self.plan]:
            if not self.launch_cfg[name].pre:
                continue
            if name == "kh":                         # both 2D coefficients
                extra += (Ny - 2) * nxc + nyc * (Nx - 2)
            else:
                extra += pre_shapes[name][0] * pre_shapes[name][1]
        return (a + bc + extra) * es

    # ------------------------------------------------------------------
    def _print_header(self):
        cfg, m = self.cfg, self.mesh
        c0 = 1.0 / math.sqrt(cfg.eps0 * cfg.mu0)
        cfl = c0 * m.dt * math.sqrt(1.0 / m.dx.min() ** 2
                                    + 1.0 / m.dy.min() ** 2)
        print(f"grid {m.Nx} x {m.Ny} (PML {cfg.nPML} cells), Nt {cfg.Nt}, "
              f"CFL {cfl:.6g}, dtype {cfg.dtype}")
        if cfl >= 1.0:
            print("WARNING: CFL >= 1, the scheme is unstable at this dt")

    def _write_snapshot(self, it: int):
        cfg, m = self.cfg, self.mesh
        n = cfg.nPML
        e = self._bufs(it & 1)["E"][n:n + cfg.Npy - 1, n:n + cfg.Npx - 1]
        if self._snap_writer is None:
            writer = (vtk_io.write_vtr if cfg.vtk == "ascii"
                      else vtk_io.write_vtr_binary)
            self._snap_writer = vtk_io.AsyncSnapshotWriter(e.shape, writer)
        name = f"E_{it:06d}.vtr"
        self._snap_writer.submit(e, os.path.join(cfg.out_dir, name),
                                 m.xc[n:n + cfg.Npx - 1],
                                 m.yc[n:n + cfg.Npy - 1])
        self.snapshots.append((cfg.at + it * m.dt, name))

    # ------------------------------------------------------------------
    def _report_errors(self):
        """Max and discrete-L2 errors of every field at the final time,
        weighted by the staggered control-volume areas."""
        cfg, m = self.cfg, self.mesh
        fin = (cfg.Nt - 1) & 1
        f = {k: v.to(torch.float64).cpu().numpy()
             for k, v in self._bufs(fin).items()}
        tb, dt = cfg.bt, m.dt
        dx, dy, xc, yc, px, py = m.dx, m.dy, m.xc, m.yc, m.px, m.py

        def stats(err, w):
            return np.abs(err).max(), math.sqrt(float((w * err * err).sum()))

        # Hx, Kx over interior rows j = 1..Ny-2
        w = dx[None, :] * (0.5 * (dy[:-1] + dy[1:]))[:, None]
        s = physics.sol_spatial(xc, py[1:-1])
        mHx, lHx = stats(f["Hx"][1:-1, :] - math.exp(tb + 0.5 * dt) * s, w)
        mKx, lKx = stats(f["Kx"][1:-1, :] - math.exp(tb) * s, w)

        # Hy, Ky over interior columns i = 1..Nx-2
        w = (0.5 * (dx[:-1] + dx[1:]))[None, :] * dy[:, None]
        s = physics.sol_spatial(px[1:-1], yc)
        mHy, lHy = stats(f["Hy"][:, 1:-1] - math.exp(tb + 0.5 * dt) * s, w)
        mKy, lKy = stats(f["Ky"][:, 1:-1] - math.exp(tb) * s, w)

        # E, J over all cells
        w = dx[None, :] * dy[:, None]
        s = physics.sol_spatial(xc, yc)
        mE, lE = stats(f["E"] - math.exp(tb) * s, w)
        mJ, lJ = stats(f["J"] - math.exp(tb + 0.5 * dt) * s, w)

        print(f"maxerr  Hx {mHx:.6e}  Hy {mHy:.6e}  Kx {mKx:.6e}  "
              f"Ky {mKy:.6e}  E {mE:.6e}  J {mJ:.6e}")
        print(f"L2err   Hx {lHx:.6e}  Hy {lHy:.6e}  Kx {lKx:.6e}  "
              f"Ky {lKy:.6e}  E {lE:.6e}  J {lJ:.6e}")
