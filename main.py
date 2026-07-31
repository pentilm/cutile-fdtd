"""Command-line entry point.

usage:
  python main.py [Npx Npy Nt [outDir]] [options]
      run the metamaterial simulation (default: 100 100 1000 output);
      open outDir/E.pvd in ParaView to play the animation
  python main.py --test N Nt [options]
      manufactured-solution accuracy test; use (N,Nt) =
      (21,81) (41,161) (81,321) (161,641): each L2 error must drop ~4x
  python main.py --bench Npx Npy Nt [options]
      timing run of the simulation setup, no file output

options:
  --dtype float64|float32   computation precision (default float64)
  --tune                    autotune kernel configs before the time loop
  --quiet                   suppress per-100-step progress lines
  --lapse N                 snapshot every N steps (default 10; for long
                            runs raise this or the run is I/O-bound)
  --vtk binary|ascii        .vtr encoding (default binary; ascii is
                            human-readable text but much slower to write)
"""
from __future__ import annotations

import argparse
import sys

import config as cfgmod
from solver import Solver


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True, usage=__doc__)
    ap.add_argument("pos", nargs="*")
    ap.add_argument("--test", nargs=2, type=int, metavar=("N", "NT"))
    ap.add_argument("--bench", nargs=3, type=int, metavar=("NPX", "NPY", "NT"))
    ap.add_argument("--dtype", default="float64",
                    choices=["float64", "float32"])
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--lapse", type=int, default=None, metavar="N")
    ap.add_argument("--vtk", default="binary", choices=["binary", "ascii"])
    args = ap.parse_args(argv)

    if args.test:
        cfg = cfgmod.verification(args.test[0], args.test[1],
                                  dtype=args.dtype, tune=args.tune)
        cfg.quiet = args.quiet
        Solver(cfg).run()
        return 0

    if args.bench:
        cfg = cfgmod.simulation(*args.bench, out_dir="", dtype=args.dtype,
                                tune=args.tune)
        cfg.lapse = 0
        cfg.quiet = True
        Solver(cfg).run_bench()
        return 0

    pos = args.pos
    npx = int(pos[0]) if len(pos) > 0 else 100
    npy = int(pos[1]) if len(pos) > 1 else 100
    nt = int(pos[2]) if len(pos) > 2 else 1000
    out = pos[3] if len(pos) > 3 else "output"
    cfg = cfgmod.simulation(npx, npy, nt, out_dir=out, dtype=args.dtype,
                            tune=args.tune)
    cfg.quiet = args.quiet
    cfg.vtk = args.vtk
    if args.lapse is not None:
        cfg.lapse = args.lapse
    Solver(cfg).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
