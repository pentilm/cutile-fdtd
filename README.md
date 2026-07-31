# 2D Metamaterial FDTD in cuTile

A GPU finite-difference time-domain (FDTD) solver for 2D metamaterial
backward-wave propagation, written in Python with
[cuTile](https://github.com/NVIDIA/cutile-python).

The solver marches Maxwell's equations coupled to Drude-model auxiliary
ODEs (fields E, Hx, Hy plus auxiliary currents J, Kx, Ky) on a non-uniform
rectangular Yee mesh: a refined metamaterial block embedded in vacuum,
surrounded by a PML absorbing frame. A modulated line current launches a
wave that visibly propagates *backward* (negative phase velocity) inside
the metamaterial slab. The package includes a manufactured-solution
accuracy test, an autotuner, and ParaView output.

## Requirements

- NVIDIA GPU supported by cuTile (Blackwell, e.g. RTX 5080), driver r580+,
  CUDA 13.1+
- Python 3.12, `cuda-tile` (developed on 1.5.0), `torch` (CUDA 13 build),
  `numpy`

## Usage

```sh
# metamaterial backward-wave simulation (default: 100 100 1000 output)
python main.py [Npx Npy Nt [outDir]]
#   open outDir/E.pvd in ParaView to play the animation

# manufactured-solution accuracy test: each refinement should reduce
# every field's L2 error by ~4x (second-order superconvergence)
python main.py --test 21 81
python main.py --test 41 161
python main.py --test 81 321
python main.py --test 161 641

# pure timing run (no file output), reports steps/s and effective bandwidth
python main.py --bench 4000 4000 300

# general options
--dtype float64|float32   # compute precision, default float64 (the
                          #  convergence test needs float64; float32 errors
                          #  saturate at ~1e-4, fine for simulation only)
--tune                    # autotune the kernels before the time loop
                          #  (results are cached in tune_cache.json)
--quiet                   # suppress progress lines
--lapse N                 # write a snapshot every N steps (default 10;
                          #  raise it for long/large runs or I/O dominates)
--vtk binary|ascii        # .vtr encoding. Default binary (appended raw,
                          #  lossless float64, ~6.7 ms/8 MB per 999^2
                          #  frame); ascii is human-readable but ~100x
                          #  slower to write
```

Large-run example: `python main.py 1000 1000 100000 out --lapse 1000` →
100 frames, ~0.8 GB, ~2700+ steps/s at 1024² fp64 on an RTX 5080, total
under a minute.

Snapshot output is **asynchronous** (`vtk_io.AsyncSnapshotWriter`): the
GPU→pinned-memory copy runs on the CUDA stream and a background thread
writes the file after the CUDA event fires; back-pressure only occurs when
all 4 buffer slots are in flight (disk can't keep up). Measured with nsys
(1024², lapse=100): each frame costs one 0.43 ms D2H on the compute
stream, ~1.5 ms/frame marginal cost (≈0.6% overhead).

Two timing caveats:

- The first launch's overhead lands in `time loop`: cuTile has a
  cross-process on-disk kernel cache (`%LOCALAPPDATA%\cutile-python\cache.db`
  on Windows, LRU, 2 GB cap, adjustable via `CUDA_TILE_CACHE_DIR` /
  `CUDA_TILE_CACHE_SIZE`); on a cache hit the first step still needs
  ~0.7 s of Python-side tracing/bytecode generation (~3.5 s full
  compilation on a miss). Long runs amortize it; `--bench` excludes it via
  warmup.
- On Windows, printing one console line costs ~10–14 ms; progress output
  is capped at ≤50 lines per run.

CUDA graphs were evaluated (`graph_test.py`): `ct.launch` can be captured
by `torch.cuda.CUDAGraph` and replays bit-identically, but at 1024² it is
only ~2% faster — of ~234 µs/step, ~228 µs is real kernel time, so launch
overhead is already pipelined away. Not integrated, but the compatibility
is verified in case smaller grids ever become launch-bound.

## Validation

- The `--test` series shows textbook second-order superconvergence: every
  one of the 12 max/L² field errors drops ~4x per mesh refinement.
- All autotuned kernel variants (tile shapes, `PRE=1`, the fused plan,
  row padding) produce results bit-identical to the default configuration.

## Design

### Three fused kernels per step

The six field-update sweeps of the scheme are fused into 3 kernels by data
dependency (`kernels.py`), submitted in order on one stream, so no explicit
synchronization is needed:

| kernel | updates | range | depends on |
|--------|---------|-------|------------|
| A `step_ej`   | E, J   | all cell centers (Ny-1)×(Nx-1) | previous layer |
| B `step_kxhx` | Kx, Hx | interior rows (Ny-2)×(Nx-1)    | E from A |
| C `step_kyhy` | Ky, Hy | interior cols (Ny-1)×(Nx-2)    | E from A |

B and C also have a fused variant `step_kh` (launch plan `"fused"`, grid
covering the union range; out-of-range loads are zero-padded and
out-of-range stores clipped by the array bounds, bit-identical to the
split kernels): E is then read from DRAM once per step instead of twice.
Which plan runs is decided by the autotuner from actual measurements and
cached.

Double time layers are swapped as tensor references in Python; launch
argument tuples for both parities are prebuilt, so the time loop performs
only 3 (or 2) `ct.launch` calls plus one (1,4) scalar-table copy per step.
All 2D field arrays have their row stride padded to a multiple of 256 B
(`device.py`; only the logical-width view is exposed, numerics untouched)
so TMA tile rows never straddle DRAM sectors.

### Key implementation techniques

- **Shifted stencil loads**: torch slice views like `Hy[:, 1:]` and
  `E[1:, :]` are passed as separate array arguments, so the same tile
  index reads the ±1 neighbor — zero copies.
- **Coefficients rebuilt in registers** (the main bandwidth saver): every
  position-dependent coefficient is reconstructed by broadcasting 1D x/y
  profile arrays (σ profiles, metamaterial indicator functions) — the
  region test factorizes as `in_meta(x,y) = mx(x)·my(y)`, and the
  non-metamaterial formulas are products of 1D factors. Steady-state DRAM
  traffic is just the six field arrays. The divide-bearing coefficients
  (cE0/cHx0/cHy0) can alternatively be loaded from precomputed 2D arrays
  (the `PRE=1` variant); the autotuner picks whichever is faster.
- **Separable manufactured solution**: exact solution `exp(t)·sin(x+y)`,
  right-hand sides g₁…g₆ = `exp(t)·G_i(x,y)`. The spatial factors G_i are
  precomputed as 2D arrays; each step only supplies 3 `exp(…)` scalars —
  no transcendentals inside the kernels.
- **fp64 precision discipline** (measured on cuda-tile 1.5.0): Python
  float literals, `Constant[float]`, and even `np.float64` runtime scalar
  arguments are all truncated to float32. Kernels therefore contain only
  dyadic-exact literals (0.5, 1.0, 2.0); every other scalar is loaded from
  fp64 device arrays `CONST`(1,8) / `STEP`(1,4) as (1,1) tiles. The
  per-step scalar table is precomputed on the GPU in chunks of 16384
  steps, so the main loop performs no H2D transfers.
- **VERIFY boundaries**: the kernels only write interior points; the
  outermost Hx/Kx rows and Hy/Ky columns are refreshed each step from the
  exact solution with 8 tiny torch ops.

### Autotuning — portable to any cuTile GPU

`--tune` runs a two-stage `ct.tune.exhaustive_search`: stage 1 sweeps
tile shape × PRE (each entry is a separate compilation, so this stage is
deliberately small), stage 2 sweeps occupancy {None,2,4,8,16} ×
`num_ctas` {1,2} (CGA, sm90+ only) around the top-3 stage-1 finalists
(plus the best tile of the other PRE variant), timed on the real problem
arrays (outputs go to cloned buffers, run state untouched). After all
kernels are tuned, the faster split/fused launch plan is chosen from the
measurements.

Results are cached in `tune_cache.json` keyed by
`GPU|dtype|mode|kernel|shape` and applied automatically on subsequent
runs. **The shipped cache contains RTX 5080 results; on any other
cuTile-capable GPU, run once with `--tune` (per dtype) to fine-tune for
your hardware** — untuned configurations fall back to safe defaults and
produce identical numerics, just less speed.

## Performance (RTX 5080, 4000×4000, fp64)

Measured DRAM bandwidth ceiling (torch d2d copy / triad): 818 / 842 GB/s
(960 nominal).

| configuration | steps/s | effective bandwidth (field-traffic model) |
|---------------|---------|-------------------------------------------|
| fp64 default (16,64) | 238 | 494 GB/s |
| fp64 after `--tune`  | 318 | **700 GB/s ≈ 83% of measured ceiling** |
| fp32 after `--tune`  | 585 | 606 GB/s (half the bytes, ~1.84× steps/s) |

Tuned configuration (cached in `tune_cache.json`): kernel A picks
`(8,64), occ=4, PRE=1` (~805 GB/s standalone ≈ 96% of ceiling), B/C pick
`(8,64)/(8,128), PRE=0` (~680–690 GB/s, limited by the unaligned interior
slices). All variants were verified bit-identical to the defaults.

ncu hardware counters (4000², fp64, tuned; on sm_120 the DRAM metrics are
named `dram__bytes_op_read/write` — `dram__bytes_read/write` return n/a):

| kernel | DRAM read+write | duration | DRAM utilization (of peak) |
|--------|-----------------|----------|----------------------------|
| step_ej   | 902 MB | 1.097 ms | **85.7%** |
| step_kxhx | 632 MB | 0.900 ms | 73.2% |
| step_kyhy | 633 MB | 0.893 ms | 73.9% |

Measured bytes deviate ~2–7% from the analytic traffic model (the model
counts only field arrays; the difference is 1D profiles and partial
sectors at tile edges). Weighted whole-step DRAM utilization ≈ 78%. B/C
trail A mainly because of the unaligned interior slices (the column slice
of kyhy shifts every row start) and the two shifted E reads.

## Files

| file | contents |
|------|----------|
| `config.py`  | run configuration (physics parameters, dtype/tune options) |
| `mesh.py`    | non-uniform Yee mesh construction (host NumPy float64) |
| `physics.py` | σ profiles, region indicators, Drude/PML coefficients, source, manufactured solution and G factors |
| `device.py`  | all device-side arrays: fields, 1D profiles, constant tables, G arrays, initial values |
| `kernels.py` | cuTile kernels (three split + one fused B/C; MODE/PRE/TY/TX compile-time specialization) |
| `solver.py`  | time loop, double buffering, boundaries, snapshots, error report, bench |
| `tuning.py`  | autotuner + JSON cache |
| `vtk_io.py`  | `.vtr`/`.pvd` output, async snapshot writer |
| `main.py`    | CLI |
| `graph_test.py` | CUDA-graph capture feasibility experiment |
