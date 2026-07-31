"""Autotuning of the three step kernels via ct.tune.exhaustive_search.

Knobs per kernel: tile shape (TY, TX), occupancy hint, and PRE (whether the
divide-bearing coefficient is loaded precomputed or rebuilt in-register).
Best configurations are cached in tune_cache.json keyed by GPU, dtype, mode
and output shape, so tuning runs once per machine/problem class.
"""
from __future__ import annotations

import itertools
import json
import os

import torch
import cuda.tile as ct

from config import SIMULATE
from kernels import KERNELS, PLANS
from solver import LaunchCfg, Solver

CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "tune_cache.json")

TILES = [(4, 128), (4, 256), (8, 64), (8, 128), (8, 256), (8, 512),
         (16, 32), (16, 64), (16, 128), (16, 256), (32, 32), (32, 64),
         (32, 128), (64, 32)]
OCCS = [None, 2, 4, 8, 16]
PRES = [0, 1]
NCTAS = [1, 2]  # CGA cluster size; >1 only meaningful on sm90+/sm100+


def _stage1_space() -> list[dict]:
    """Tile shape x PRE sweep at default occupancy (each entry is a separate
    kernel compilation, so this stage is kept as small as possible)."""
    return [dict(ty=ty, tx=tx, occ=None, pre=pre, ncta=1)
            for (ty, tx), pre in itertools.product(TILES, PRES)]


def _stage2_space(finalists: list[dict]) -> list[dict]:
    """Occupancy x num_ctas sweep around the top stage-1 tile shapes (the
    tile ranking at default occupancy can differ from the joint optimum, so
    several finalists are carried over)."""
    cc = torch.cuda.get_device_capability()
    nctas = NCTAS if cc >= (9, 0) else [1]
    return [dict(ty=f["ty"], tx=f["tx"], occ=occ, pre=f["pre"], ncta=ncta)
            for f in finalists
            for occ, ncta in itertools.product(OCCS, nctas)
            if not (occ is None and ncta == 1)]


def _cache_key(solver: Solver, name: str) -> str:
    rows, cols = solver.out_shape(name if name != "plan" else "ej")
    gpu = torch.cuda.get_device_name().replace(" ", "_")
    mode = "sim" if solver.cfg.mode == SIMULATE else "ver"
    return f"{gpu}|{solver.cfg.dtype}|{mode}|{name}|{rows}x{cols}"


def _load_cache() -> dict:
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as f:
            return json.load(f)
    return {}


def _save_cache(cache: dict):
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=1)


def apply_cached(solver: Solver) -> bool:
    """Apply cached tuning results if present; True if all kernels of the
    cached (or default) plan hit."""
    cache = _load_cache()
    p = cache.get(_cache_key(solver, "plan"))
    if p is not None:
        solver.plan = p["plan"]
    hit = True
    for name in PLANS[solver.plan]:
        e = cache.get(_cache_key(solver, name))
        if e is None:
            hit = False
            continue
        solver.launch_cfg[name] = LaunchCfg(e["ty"], e["tx"], e["occ"],
                                            e["pre"], e.get("ncta"))
    return hit


def autotune(solver: Solver):
    """Search all configurations for each kernel on the real problem arrays
    (outputs cloned so the run state is untouched) and cache the winners."""
    dev = solver.dev
    dev.build_precomputed()
    cache = _load_cache()
    best_us: dict[str, float] = {}

    for name in KERNELS:
        rows, cols = solver.out_shape(name)

        # tuning must not corrupt the run state: write into cloned buffers
        clones = {k: [t.clone() for t in getattr(dev, k)]
                  for k in ("E", "J", "Hx", "Kx", "Hy", "Ky")}

        def bufs(idx, _c=clones):
            real = solver._bufs(idx)
            return ({k: _c[k][idx] for k in _c} if idx == 1 else real)

        def grid_fn(cfg, _r=rows, _co=cols):
            return (ct.cdiv(_r, cfg["ty"]), ct.cdiv(_co, cfg["tx"]), 1)

        def args_fn(cfg, _n=name, _b=bufs):
            lc = LaunchCfg(cfg["ty"], cfg["tx"], cfg["occ"], cfg["pre"],
                           cfg["ncta"])
            return solver.kernel_args(_n, _b(1), _b(0), lc)

        def hints_fn(cfg):
            h = {}
            if cfg["occ"]:
                h["occupancy"] = cfg["occ"]
            if cfg.get("ncta", 1) and cfg["ncta"] != 1:
                h["num_ctas"] = cfg["ncta"]
            return h

        # stage 1: tile shape x PRE; stage 2: occupancy x num_ctas around
        # the winner (two small sweeps instead of one huge product)
        space = _stage1_space()
        print(f"[tune] {name}: stage 1, {len(space)} configs "
              f"on {rows}x{cols} ...")
        result = ct.tune.exhaustive_search(
            space, solver.stream, grid_fn, KERNELS[name], args_fn, hints_fn,
            quiet=solver.cfg.quiet)
        best = result.best
        ranked = sorted(result.successes, key=lambda m: m.mean_us)
        finalists = [m.config for m in ranked[:3]]
        # occupancy hints can flip the PRE tradeoff, so make sure both PRE
        # variants are represented in the stage-2 sweep
        for pre in PRES:
            if not any(f["pre"] == pre for f in finalists):
                cand = next((m.config for m in ranked
                             if m.config["pre"] == pre), None)
                if cand is not None:
                    finalists.append(cand)
        space2 = _stage2_space(finalists)
        print(f"[tune] {name}: stage 1 best {best.config} "
              f"({best.mean_us:.1f} us); stage 2, {len(space2)} configs ...")
        result2 = ct.tune.exhaustive_search(
            space2, solver.stream, grid_fn, KERNELS[name], args_fn, hints_fn,
            quiet=solver.cfg.quiet)
        if result2.best.mean_us < best.mean_us:
            best = result2.best
        cfg = best.config
        print(f"[tune] {name}: best {cfg} ({best.mean_us:.1f} us)")
        solver.launch_cfg[name] = LaunchCfg(cfg["ty"], cfg["tx"], cfg["occ"],
                                            cfg["pre"], cfg["ncta"])
        cache[_cache_key(solver, name)] = {
            "ty": cfg["ty"], "tx": cfg["tx"], "occ": cfg["occ"],
            "pre": cfg["pre"], "ncta": cfg["ncta"], "us": best.mean_us}
        best_us[name] = best.mean_us
        del clones

    # pick the faster launch plan: split (3 kernels) vs fused B+C (2 kernels)
    split_us = best_us["kxhx"] + best_us["kyhy"]
    solver.plan = "fused" if best_us["kh"] < split_us else "split"
    print(f"[tune] plan: fused B+C {best_us['kh']:.1f} us vs "
          f"split {split_us:.1f} us -> {solver.plan}")
    cache[_cache_key(solver, "plan")] = {"plan": solver.plan}
    _save_cache(cache)
