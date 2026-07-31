"""cuTile kernels: three fused update kernels per time step.

Dependency-preserving fusion of the six field-update sweeps of the scheme:

  kernel A (step_ej):   E then J          on cell centers   (Ny-1, Nx-1)
  kernel B (step_kxhx): Kx then Hx        on interior rows  (Ny-2, Nx-1)
  kernel C (step_kyhy): Ky then Hy        on interior cols  (Ny-1, Nx-2)

A must run before B and C (they read the new E); B and C are independent.
All three are launched on one stream, so stream order enforces this.

Element-shifted stencil access is realized by passing shifted torch views
(e.g. Hy[:, 1:]) as separate array arguments; loads at the same tile index
then read neighbor data (zero-copy, validated by probe scripts).

Precision rules (validated on cuda-tile 1.5.0):
  * Python float literals and Constant[float] parameters are truncated to
    float32. Only dyadic literals (0.5, 1.0, 2.0) may appear in tile math.
  * All other scalars are loaded from small device arrays:
      CONST (1,8): [dt, 1/dt, cJ0m, cJ1m, cJdm, cK0m, cK1m, cKdm]
      STEP  (1,4): [exp(t-dt/2), exp(t), exp(t+dt/2), source amplitude]
    (the exp entries are used in VERIFY mode, the amplitude in SIMULATE)

Compile-time Constants:
  MODE: 0 = SIMULATE (no g terms, source override active)
        1 = VERIFY   (adds exp(.)*G_i right-hand sides)
  PRE:  0 = compute the divide-bearing coefficient (cE0/cHx0/cHy0) on the
            fly from 1D profile arrays (bandwidth-lean)
        1 = load it from a precomputed 2D array (flop-lean)
  TY, TX: tile shape (powers of two) -- the autotuner's main knobs.

All position-dependent coefficients are reconstructed in-register from 1D
x/y profile arrays (sigma profiles, metamaterial indicators): the region
logic factorizes as in_meta(x,y) = mx(x)*my(y), and the non-meta formulas
are products of 1D factors. This keeps steady-state DRAM traffic to the six
field arrays only.
"""
from __future__ import annotations

import cuda.tile as ct

CI = ct.Constant[int]
_Z = ct.PaddingMode.ZERO


# ---------------------------------------------------------------------------
# kernel A: E and J at cell centers, full (Ny-1, Nx-1) range
#
#   E_new = cE0 * ( dHy*invdx - dHx*invdy - J_prev + cE1*E_prev [+ e_h*G3] )
#   E_new = source override on the line cells      (SIMULATE only)
#   J_new = cJ0 * ( cJd*E_new + cJ1*J_prev [+ e_f*G4] )
# ---------------------------------------------------------------------------
@ct.kernel
def step_ej(E_o, J_o, E_p, J_p, Hy_l, Hy_r, Hx_d, Hx_u,
            invdx, invdy, eAx, eAy, eBx, eBy, sJx, syc, mmx, mmy,
            mxs, mys, prof, G3, G4, cE0_2d, CONST, STEP,
            MODE: CI, PRE: CI, TY: CI, TX: CI):
    bi, bj = ct.bid(0), ct.bid(1)

    ep = ct.load(E_p, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    jp = ct.load(J_p, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    hyl = ct.load(Hy_l, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    hyr = ct.load(Hy_r, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    hxd = ct.load(Hx_d, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    hxu = ct.load(Hx_u, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)

    ix = ct.load(invdx, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    iy = ct.load(invdy, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    bxr = ct.load(eBx, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    byc = ct.load(eBy, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)

    if PRE == 1:
        ce0 = ct.load(cE0_2d, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    else:
        axr = ct.load(eAx, index=(0, bj), shape=(1, TX), padding_mode=_Z)
        ayc = ct.load(eAy, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
        ce0 = 1.0 / (axr + ayc)
    ce1 = bxr + byc

    rhs = (hyr - hyl) * ix - (hxu - hxd) * iy - jp + ce1 * ep
    if MODE == 1:
        e_h = ct.load(STEP, index=(0, 0), shape=(1, 1), padding_mode=_Z)
        g3t = ct.load(G3, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
        rhs = rhs + e_h * g3t
    e = ce0 * rhs

    if MODE == 0:
        mx = ct.load(mxs, index=(0, bj), shape=(1, TX), padding_mode=_Z)
        my = ct.load(mys, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
        pf = ct.load(prof, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
        amp = ct.load(STEP, index=(0, 3), shape=(1, 1), padding_mode=_Z)
        e = ct.where((mx * my) > 0.5, amp * pf, e)

    ct.store(E_o, index=(bi, bj), tile=e, latency=3)

    # J: auxiliary ODE at cell centers, driven by the E just computed
    mmxt = ct.load(mmx, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    mmyt = ct.load(mmy, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    meta = (mmxt * mmyt) > 0.5

    c_dt = ct.load(CONST, index=(0, 0), shape=(1, 1), padding_mode=_Z)
    c_idt = ct.load(CONST, index=(0, 1), shape=(1, 1), padding_mode=_Z)
    c_j0m = ct.load(CONST, index=(0, 2), shape=(1, 1), padding_mode=_Z)
    c_j1m = ct.load(CONST, index=(0, 3), shape=(1, 1), padding_mode=_Z)
    c_jdm = ct.load(CONST, index=(0, 4), shape=(1, 1), padding_mode=_Z)

    sjx = ct.load(sJx, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    syt = ct.load(syc, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)

    cj0 = ct.where(meta, c_j0m, c_dt)
    cj1 = ct.where(meta, c_j1m, c_idt)
    cjd = ct.where(meta, c_jdm, sjx * syt)

    jr = cjd * e + cj1 * jp
    if MODE == 1:
        e_f = ct.load(STEP, index=(0, 1), shape=(1, 1), padding_mode=_Z)
        g4t = ct.load(G4, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
        jr = jr + e_f * g4t
    ct.store(J_o, index=(bi, bj), tile=cj0 * jr, latency=3)


# ---------------------------------------------------------------------------
# kernel B: Kx and Hx at horizontal edge midpoints, interior rows.
# All array arguments are views aligned to rows 1..Ny-2 of the full arrays.
#
#   Kx_new = cKx0 * ( cKxd*Hx_prev + cKx1*Kx_prev [+ e_h*G5] )
#   Hx_new = cHx0 * ( -(dE/dy) - Kx_new + cHx1*Hx_prev [+ e_f*G1] )
# ---------------------------------------------------------------------------
@ct.kernel
def step_kxhx(Hx_o, Kx_o, Hx_p, Kx_p, E_hi, E_lo,
              invdyd, hAx, hAy, hBx, hBy, mmx, mmy, ck0x, ck1x,
              kxda, kxdb, syn, G5, G1, cHx0_2d, CONST, STEP,
              MODE: CI, PRE: CI, TY: CI, TX: CI):
    bi, bj = ct.bid(0), ct.bid(1)

    hxp = ct.load(Hx_p, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    kxp = ct.load(Kx_p, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    ehi = ct.load(E_hi, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    elo = ct.load(E_lo, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)

    mmxt = ct.load(mmx, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    mmyt = ct.load(mmy, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    meta = (mmxt * mmyt) > 0.5

    c_k0m = ct.load(CONST, index=(0, 5), shape=(1, 1), padding_mode=_Z)
    c_k1m = ct.load(CONST, index=(0, 6), shape=(1, 1), padding_mode=_Z)
    c_kdm = ct.load(CONST, index=(0, 7), shape=(1, 1), padding_mode=_Z)

    k0x = ct.load(ck0x, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    k1x = ct.load(ck1x, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    kda = ct.load(kxda, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    kdb = ct.load(kxdb, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    syt = ct.load(syn, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)

    ck0 = ct.where(meta, c_k0m, k0x)
    ck1 = ct.where(meta, c_k1m, k1x)
    ckd = ct.where(meta, c_kdm, kda - kdb * syt)

    kr = ckd * hxp + ck1 * kxp
    if MODE == 1:
        e_h = ct.load(STEP, index=(0, 0), shape=(1, 1), padding_mode=_Z)
        g5t = ct.load(G5, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
        kr = kr + e_h * g5t
    kx = ck0 * kr
    ct.store(Kx_o, index=(bi, bj), tile=kx, latency=3)

    if PRE == 1:
        ch0 = ct.load(cHx0_2d, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    else:
        haxr = ct.load(hAx, index=(0, bj), shape=(1, TX), padding_mode=_Z)
        hayc = ct.load(hAy, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
        ch0 = 1.0 / (haxr + hayc)
    hbxr = ct.load(hBx, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    hbyc = ct.load(hBy, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    ch1 = hbxr + hbyc

    idy = ct.load(invdyd, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    hr = (elo - ehi) * idy - kx + ch1 * hxp
    if MODE == 1:
        e_f = ct.load(STEP, index=(0, 1), shape=(1, 1), padding_mode=_Z)
        g1t = ct.load(G1, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
        hr = hr + e_f * g1t
    ct.store(Hx_o, index=(bi, bj), tile=ch0 * hr, latency=3)


# ---------------------------------------------------------------------------
# kernel C: Ky and Hy at vertical edge midpoints, interior columns.
# All array arguments are views aligned to columns 1..Nx-2.
#
#   Ky_new = cKy0 * ( cKyd*Hy_prev + cKy1*Ky_prev [+ e_h*G6] )
#   Hy_new = cHy0 * ( +(dE/dx) - Ky_new + cHy1*Hy_prev [+ e_f*G2] )
# ---------------------------------------------------------------------------
@ct.kernel
def step_kyhy(Hy_o, Ky_o, Hy_p, Ky_p, E_r, E_l,
              invdxd, cAx, cAy, cBx, cBy, mmx, mmy, ck0y, ck1y,
              kyda, kydb, sxn, G6, G2, cHy0_2d, CONST, STEP,
              MODE: CI, PRE: CI, TY: CI, TX: CI):
    bi, bj = ct.bid(0), ct.bid(1)

    hyp = ct.load(Hy_p, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    kyp = ct.load(Ky_p, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    er = ct.load(E_r, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    el = ct.load(E_l, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)

    mmxt = ct.load(mmx, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    mmyt = ct.load(mmy, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    meta = (mmxt * mmyt) > 0.5

    c_k0m = ct.load(CONST, index=(0, 5), shape=(1, 1), padding_mode=_Z)
    c_k1m = ct.load(CONST, index=(0, 6), shape=(1, 1), padding_mode=_Z)
    c_kdm = ct.load(CONST, index=(0, 7), shape=(1, 1), padding_mode=_Z)

    k0y = ct.load(ck0y, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    k1y = ct.load(ck1y, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    kda = ct.load(kyda, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    kdb = ct.load(kydb, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    sxt = ct.load(sxn, index=(0, bj), shape=(1, TX), padding_mode=_Z)

    ck0 = ct.where(meta, c_k0m, k0y)
    ck1 = ct.where(meta, c_k1m, k1y)
    ckd = ct.where(meta, c_kdm, kda - kdb * sxt)

    kr = ckd * hyp + ck1 * kyp
    if MODE == 1:
        e_h = ct.load(STEP, index=(0, 0), shape=(1, 1), padding_mode=_Z)
        g6t = ct.load(G6, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
        kr = kr + e_h * g6t
    ky = ck0 * kr
    ct.store(Ky_o, index=(bi, bj), tile=ky, latency=3)

    if PRE == 1:
        ch0 = ct.load(cHy0_2d, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    else:
        caxr = ct.load(cAx, index=(0, bj), shape=(1, TX), padding_mode=_Z)
        cayc = ct.load(cAy, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
        ch0 = 1.0 / (caxr + cayc)
    cbxr = ct.load(cBx, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    cbyc = ct.load(cBy, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    ch1 = cbxr + cbyc

    idx = ct.load(invdxd, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    hr = (er - el) * idx - ky + ch1 * hyp
    if MODE == 1:
        e_f = ct.load(STEP, index=(0, 1), shape=(1, 1), padding_mode=_Z)
        g2t = ct.load(G2, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
        hr = hr + e_f * g2t
    ct.store(Hy_o, index=(bi, bj), tile=ch0 * hr, latency=3)


# ---------------------------------------------------------------------------
# kernel D: fused B+C (Kx,Hx,Ky,Hy in one launch).
# B and C are independent and both read the freshly written E; fusing them
# lets the E tiles be fetched from DRAM once instead of twice (E is far
# larger than L2, so back-to-back kernels get no inter-kernel reuse) and
# gives the scheduler twice the independent work per CTA to hide latency.
# Grid covers the union range (Ny-1, Nx-1); the B half is degenerate on the
# last tile row and the C half on the last tile column -- out-of-range loads
# are zero-padded and out-of-range stores are clipped by the array bounds,
# so both halves remain bit-identical to the split kernels.
# ---------------------------------------------------------------------------
@ct.kernel
def step_kh(Hx_o, Kx_o, Hx_p, Kx_p, E_hi, E_lo,
            invdyd, hAx, hAy, hBx, hBy, mmxB, mmyB, ck0x, ck1x,
            kxda, kxdb, syn, G5, G1, cHx0_2d,
            Hy_o, Ky_o, Hy_p, Ky_p, E_r, E_l,
            invdxd, cAx, cAy, cBx, cBy, mmxC, mmyC, ck0y, ck1y,
            kyda, kydb, sxn, G6, G2, cHy0_2d,
            CONST, STEP, MODE: CI, PRE: CI, TY: CI, TX: CI):
    bi, bj = ct.bid(0), ct.bid(1)

    c_k0m = ct.load(CONST, index=(0, 5), shape=(1, 1), padding_mode=_Z)
    c_k1m = ct.load(CONST, index=(0, 6), shape=(1, 1), padding_mode=_Z)
    c_kdm = ct.load(CONST, index=(0, 7), shape=(1, 1), padding_mode=_Z)

    # ---- B half: Kx, Hx on interior rows ---------------------------------
    hxp = ct.load(Hx_p, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    kxp = ct.load(Kx_p, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    ehi = ct.load(E_hi, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    elo = ct.load(E_lo, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)

    mmxt = ct.load(mmxB, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    mmyt = ct.load(mmyB, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    meta = (mmxt * mmyt) > 0.5

    k0x = ct.load(ck0x, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    k1x = ct.load(ck1x, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    kda = ct.load(kxda, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    kdb = ct.load(kxdb, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    syt = ct.load(syn, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)

    ck0 = ct.where(meta, c_k0m, k0x)
    ck1 = ct.where(meta, c_k1m, k1x)
    ckd = ct.where(meta, c_kdm, kda - kdb * syt)

    kr = ckd * hxp + ck1 * kxp
    if MODE == 1:
        e_h = ct.load(STEP, index=(0, 0), shape=(1, 1), padding_mode=_Z)
        g5t = ct.load(G5, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
        kr = kr + e_h * g5t
    kx = ck0 * kr
    ct.store(Kx_o, index=(bi, bj), tile=kx, latency=3)

    if PRE == 1:
        ch0 = ct.load(cHx0_2d, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    else:
        haxr = ct.load(hAx, index=(0, bj), shape=(1, TX), padding_mode=_Z)
        hayc = ct.load(hAy, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
        ch0 = 1.0 / (haxr + hayc)
    hbxr = ct.load(hBx, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    hbyc = ct.load(hBy, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    ch1 = hbxr + hbyc

    idy = ct.load(invdyd, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    hr = (elo - ehi) * idy - kx + ch1 * hxp
    if MODE == 1:
        e_f = ct.load(STEP, index=(0, 1), shape=(1, 1), padding_mode=_Z)
        g1t = ct.load(G1, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
        hr = hr + e_f * g1t
    ct.store(Hx_o, index=(bi, bj), tile=ch0 * hr, latency=3)

    # ---- C half: Ky, Hy on interior columns ------------------------------
    hyp = ct.load(Hy_p, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    kyp = ct.load(Ky_p, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    er = ct.load(E_r, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    el = ct.load(E_l, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)

    mmxt2 = ct.load(mmxC, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    mmyt2 = ct.load(mmyC, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    meta2 = (mmxt2 * mmyt2) > 0.5

    k0y = ct.load(ck0y, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    k1y = ct.load(ck1y, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    kda2 = ct.load(kyda, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    kdb2 = ct.load(kydb, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    sxt = ct.load(sxn, index=(0, bj), shape=(1, TX), padding_mode=_Z)

    ck0y_t = ct.where(meta2, c_k0m, k0y)
    ck1y_t = ct.where(meta2, c_k1m, k1y)
    ckdy_t = ct.where(meta2, c_kdm, kda2 - kdb2 * sxt)

    kr2 = ckdy_t * hyp + ck1y_t * kyp
    if MODE == 1:
        e_h2 = ct.load(STEP, index=(0, 0), shape=(1, 1), padding_mode=_Z)
        g6t = ct.load(G6, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
        kr2 = kr2 + e_h2 * g6t
    ky = ck0y_t * kr2
    ct.store(Ky_o, index=(bi, bj), tile=ky, latency=3)

    if PRE == 1:
        ch0y = ct.load(cHy0_2d, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
    else:
        caxr = ct.load(cAx, index=(0, bj), shape=(1, TX), padding_mode=_Z)
        cayc = ct.load(cAy, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
        ch0y = 1.0 / (caxr + cayc)
    cbxr = ct.load(cBx, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    cbyc = ct.load(cBy, index=(bi, 0), shape=(TY, 1), padding_mode=_Z)
    ch1y = cbxr + cbyc

    idx = ct.load(invdxd, index=(0, bj), shape=(1, TX), padding_mode=_Z)
    hr2 = (er - el) * idx - ky + ch1y * hyp
    if MODE == 1:
        e_f2 = ct.load(STEP, index=(0, 1), shape=(1, 1), padding_mode=_Z)
        g2t = ct.load(G2, index=(bi, bj), shape=(TY, TX), padding_mode=_Z, latency=10)
        hr2 = hr2 + e_f2 * g2t
    ct.store(Hy_o, index=(bi, bj), tile=ch0y * hr2, latency=3)


KERNELS = {"ej": step_ej, "kxhx": step_kxhx, "kyhy": step_kyhy,
           "kh": step_kh}

# the two interchangeable launch plans for one time step (A -> {B,C})
PLANS = {"split": ("ej", "kxhx", "kyhy"), "fused": ("ej", "kh")}

_hinted_cache: dict = {}


def kernel_with_hints(name: str, occupancy: int | None,
                      num_ctas: int | None = None):
    """Return the kernel object, optionally with occupancy / num_ctas
    (CGA cluster size, Blackwell) hints applied."""
    key = (name, occupancy, num_ctas)
    if key not in _hinted_cache:
        k = KERNELS[name]
        hints = {}
        if occupancy is not None:
            hints["occupancy"] = occupancy
        if num_ctas is not None and num_ctas != 1:
            hints["num_ctas"] = num_ctas
        if hints:
            k = k.replace_hints(**hints)
        _hinted_cache[key] = k
    return _hinted_cache[key]
