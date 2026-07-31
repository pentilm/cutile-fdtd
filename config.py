"""Run configuration for the cuTile FDTD solver."""
from __future__ import annotations

import math
from dataclasses import dataclass

SIMULATE = 0
VERIFY = 1


@dataclass
class Config:
    mode: int

    # resolution: Npx x Npy grid points across the physical domain, Nt time
    # levels in [at, bt]; nPML extra cells are added on each side
    Npx: int
    Npy: int
    Nt: int
    nPML: int

    # physical domain and time interval
    apx: float
    bpx: float
    apy: float
    bpy: float
    at: float
    bt: float

    # metamaterial block [xM0,xM1] x [yM0,yM1]; its cells are p_co times the
    # size of the outer cells (p_co < 1 refines the block)
    xM0: float
    xM1: float
    yM0: float
    yM1: float
    p_co: float

    # material constants: background eps/mu and the Drude-model parameters
    eps0: float
    mu0: float
    wpe: float
    wpm: float
    ge: float
    gm: float

    # PML profile: quartic sigma with amplitude -log(refl)*5*cv/(2*width)
    cv: float
    refl: float

    # current source on the line x = xf, yf1 < y < yf2 (SIMULATE only)
    xf: float
    yf1: float
    yf2: float
    src_f0: float
    src_m: float
    src_k: float

    # output: E snapshot over the physical domain every `lapse` steps
    lapse: int
    out_dir: str

    # GPU execution options (cuTile version only)
    dtype: str = "float64"  # "float64" | "float32"
    tune: bool = False      # run the autotuner before the time loop
    quiet: bool = False
    vtk: str = "binary"     # "binary" | "ascii" (ascii = plain text, slow)


def simulation(Npx: int = 100, Npy: int = 100, Nt: int = 1000,
               out_dir: str = "output", dtype: str = "float64",
               tune: bool = False) -> Config:
    wpe = 2.0 * math.pi * math.sqrt(2.0) * 30e9
    return Config(
        mode=SIMULATE,
        Npx=Npx, Npy=Npy, Nt=Nt, nPML=12,
        apx=0.0, bpx=0.07, apy=0.0, bpy=0.064,
        at=0.0, bt=1e-9,
        xM0=0.024, xM1=0.054, yM0=0.002, yM1=0.062, p_co=0.5,
        eps0=8.85e-12, mu0=4.0 * math.pi * 1e-7,
        wpe=wpe, wpm=wpe, ge=1e8, gm=1e8,
        cv=3.0e8, refl=1e-7,
        xf=0.004, yf1=0.027, yf2=0.037,
        src_f0=30e9, src_m=2.0, src_k=100.0,
        lapse=10, out_dir=out_dir,
        dtype=dtype, tune=tune,
    )


def verification(N: int, Nt: int, dtype: str = "float64",
                 tune: bool = False) -> Config:
    """O(1)-scaled manufactured-solution test with nPML = (N-1)/5; use the
    (N, Nt) pairs (21,81) (41,161) (81,321) (161,641) -> each L2 error
    drops ~4x."""
    return Config(
        mode=VERIFY,
        Npx=N, Npy=N, Nt=Nt, nPML=(N - 1) // 5,
        apx=0.0, bpx=1.0, apy=0.0, bpy=1.0,
        at=0.0, bt=1.0,
        xM0=0.25, xM1=0.5, yM0=0.25, yM1=0.5, p_co=0.5,
        eps0=1.0, mu0=1.0,
        wpe=1.0, wpm=1.0, ge=1.0, gm=1.0,
        cv=1.0, refl=0.1,
        xf=0.1, yf1=0.3, yf2=0.4,          # source unused in VERIFY mode
        src_f0=1.0, src_m=2.0, src_k=100.0,
        lapse=0, out_dir="",
        dtype=dtype, tune=tune,
    )
