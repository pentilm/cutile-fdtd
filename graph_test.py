"""Feasibility test: can cuTile kernel launches be captured in a CUDA graph?

1. Build the 1024^2 SIMULATE solver, warm up (JIT compile).
2. Freeze per-step scalars, save field state.
3. Reference: run 20 steps eagerly; save E.
4. Restore state; capture one 2-step parity pair in a CUDA graph; replay 10x.
5. Compare E bitwise; time eager vs graph replay.
"""
import sys
import time

import torch

import cuda.tile as ct
import config as cfgmod
from solver import Solver

cfg = cfgmod.simulation(1000, 1000, 100000, out_dir="", dtype="float64")
cfg.lapse = 0
cfg.quiet = True
s = Solver(cfg)
s._prepare_step_args()

# warm up / JIT compile both parities (STEP stays zero -> amp 0, fine)
for it in range(1, 5):
    for kern, grid, args in s._step_args[it & 1]:
        ct.launch(torch.cuda.current_stream(), grid, kern, args)
torch.cuda.synchronize()

fields = [t for name in ("E", "J", "Hx", "Kx", "Hy", "Ky")
          for t in getattr(s.dev, name)]
saved = [t.clone() for t in fields]

def run_pair_eager(n):
    st = torch.cuda.current_stream()
    for _ in range(n):
        for par in (1, 0):
            for kern, grid, args in s._step_args[par]:
                ct.launch(st, grid, kern, args)

# ---- reference: 10 pairs eager
run_pair_eager(10)
torch.cuda.synchronize()
e_ref = s.dev.E[0].clone()

# ---- restore, capture, replay
for t, sv in zip(fields, saved):
    t.copy_(sv)
torch.cuda.synchronize()

g = torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(g):
        st = torch.cuda.current_stream()
        for par in (1, 0):
            for kern, grid, args in s._step_args[par]:
                ct.launch(st, grid, kern, args)
except Exception as exc:
    print(f"CAPTURE FAILED: {type(exc).__name__}: {exc}")
    sys.exit(1)
print("capture: OK")

for _ in range(10):
    g.replay()
torch.cuda.synchronize()
same = torch.equal(s.dev.E[0], e_ref)
print(f"replay result bitwise equal to eager: {same}")

# ---- timing
def timeit(fn, iters):
    fn(3)  # warm
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn(iters)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters / 2  # per step

t_eager = timeit(lambda n: run_pair_eager(n), 200)
t_graph = timeit(lambda n: [g.replay() for _ in range(n)], 200)
print(f"eager : {t_eager * 1e6:7.1f} us/step ({1 / t_eager:.0f} steps/s)")
print(f"graph : {t_graph * 1e6:7.1f} us/step ({1 / t_graph:.0f} steps/s)")
print(f"speedup {t_eager / t_graph:.2f}x")
