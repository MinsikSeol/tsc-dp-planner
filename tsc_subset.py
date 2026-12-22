"""
tsc_subset.py -- subset TSC-DP: the order in which adapters are frozen is chosen by the planner, not assumed.

tsc_dp.py restricts every stage to a suffix S_k = {l in base : l >= b_k} ("bottom first" is assumed).  Here a stage may
be ANY non-empty subset of the previous stage (S_1 = base, S_1 > S_2 > ... > S_K, K <= 3).  The search is exact
enumeration: every chain of nested subsets x every pair of switch times on the grid (spread10, K = 3: about 57k chains x
171 time pairs, a few seconds with numpy).

What "best" means here: the best plan AMONG SCHEDULES WITHOUT RE-ENTRY (a frozen layer never trains again), on the
grid, with at most K stages, under the given ledger and values.  Freezing for good is a design choice, not a theorem:
with per-layer values a schedule that trains a frozen layer again can have a higher value for the same budget.
  Example: 5 layers, base {1, 4}, 4 slots of 10 steps, J/step = 7 + 7 d + 12 L, values per slot {1: 16 15 13 8,
  4: 10 8 8 6}, budget 1.6 kJ.  Best without re-entry: {1,4} then {4}, value 48.  {1,4} then {1} then {4}: value 55.
With equal, non-increasing values for every layer (--weights equal) neither re-entry nor another freezing order helps:
a suffix is the cheapest set of its size, and moving the larger sets to the earlier slots keeps the cost and does not
lower the value.
None of this is a statement about the accuracy of the trained model.

Per-layer value from a gradient profile (micro-batch 1 x accum M):
  with g_m the gradient added by micro-batch m (loss already divided by M), per layer
    A = sum_m |g_m|^2,   S = |sum_m g_m|^2
    tr(Sigma) = (M A - S) M / (M - 1),   |G|^2 = S - tr(Sigma) / M        (per-sample covariance, true gradient)
    u_l = |G|^2 / (1 + B_noise / M),     B_noise = tr(Sigma) / |G|^2      (McCandlish et al. 1812.06162: SGD
  progress per step; a heuristic under AdamW).  Averaged over each 50-step slot, clipped at 0.
--weights equal: u_l(t) = B / (B + B_noise(t)) for every layer (the tsc_dp.py utility); must reproduce tsc_dp.py.

Output: plan JSON with 'best' (schedule string for train_tsc.py), per-K bests, the best SUFFIX plan under the same
values (for comparison), and the top alternatives.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)
from tsc_dp import bnoise_fn, check_ledger, check_plan_args, check_value, parse_layers  # noqa: E402

MAX_BASE = 12      # the number of subset chains grows as 4^layers


def profile_values(path, base, n_slots, grid):
    """Per-layer value per slot from grad_stats.json -> array [len(base), n_slots] (value summed over the slot)."""
    gs = json.load(open(path))
    M = float(gs["accum"])
    lay = gs["layers"]
    A = np.array(gs["A"], dtype=float)          # [steps, layers]
    S = np.array(gs["Bsum"], dtype=float)
    steps = A.shape[0]
    out = np.zeros((len(base), n_slots))
    info = []
    for i, l in enumerate(base):
        if l not in lay:
            raise ValueError(f"layer {l} missing from the profile {lay}")
        j = lay.index(l)
        for s in range(n_slots):
            a, b = s * grid, min((s + 1) * grid, steps)
            if a >= steps:
                out[i, s] = out[i, s - 1]       # profile shorter than the run: hold the last slot
                continue
            Am, Sm = A[a:b, j].mean(), S[a:b, j].mean()
            tr = max((M * Am - Sm) * M / (M - 1), 0.0)
            g2 = max(Sm - tr / M, 0.0)
            u = g2 * g2 / (g2 + tr / M) if g2 > 0 else 0.0
            out[i, s] = u * grid
            info.append({"layer": l, "slot": s, "G2": g2, "trSigma": tr,
                         "B_noise": (tr / g2) if g2 > 0 else None, "u": u})
    return out, info


def equal_values(base, n_slots, grid, bn_spec, B):
    bn = bnoise_fn(bn_spec)
    slot = np.array([sum(B / (B + bn(t)) for t in range(s * grid, (s + 1) * grid)) for s in range(n_slots)])
    return np.tile(slot, (len(base), 1))


def submasks(m, allowed=None):
    """Proper non-empty submasks of m (only those in `allowed`, if given)."""
    s = (m - 1) & m
    while s:
        if allowed is None or s in allowed:
            yield s
        s = (s - 1) & m


def solve(base, vals, args, allowed=None):
    check_plan_args(args.steps, args.grid, args.budget_kj, args.min_first)
    m = len(base)
    n = args.steps // args.grid
    full = (1 << m) - 1
    idx = np.arange(1 << m)
    bits = ((idx[:, None] >> np.arange(m)[None, :]) & 1).astype(float)          # [2^m, m]
    cnt = bits.sum(1)
    base_arr = np.array(base)
    minl = np.array([base_arr[bits[k] > 0].min() if k else args.n_layers for k in idx])
    rate = args.scale * (args.c0 + args.c_chain * (args.n_layers - minl) + args.c_port * cnt)   # J/step
    rate[0] = np.inf
    P = np.concatenate([np.zeros((m, 1)), np.cumsum(vals, axis=1)], axis=1)        # [m, n+1]
    C = bits @ P                                                                   # [2^m, n+1] cumulative value
    G, budget = args.grid, args.budget_kj * 1000.0
    best = {}

    def consider(K, E, U, chain, times):
        if E > budget + 1e-6:
            return
        key = (U, -E)
        if K not in best or key > best[K][0]:
            best[K] = (key, chain, times, E, U)

    E1 = G * n * rate[full]
    consider(1, E1, C[full, n], (full,), ())
    # K = 2: base for T1 slots, then S2
    T1 = np.arange(args.min_first, n)
    for s2 in submasks(full, allowed):
        E = G * (T1 * rate[full] + (n - T1) * rate[s2])
        U = C[full, T1] + C[s2, n] - C[s2, T1]
        ok = E <= budget + 1e-6
        if ok.any():
            i = np.argmax(np.where(ok, U, -np.inf))
            consider(2, E[i], U[i], (full, s2), (int(T1[i]),))
    # K = 3
    pairs = np.array([(a, b) for a in range(args.min_first, n) for b in range(a + 1, n)])
    if len(pairs):
        t1, t2 = pairs[:, 0], pairs[:, 1]
        for s2 in submasks(full, allowed):
            s3s = np.fromiter(submasks(s2, allowed), dtype=np.int64)
            if not len(s3s):
                continue
            E = G * (t1[None, :] * rate[full] + (t2 - t1)[None, :] * rate[s2] + (n - t2)[None, :] * rate[s3s][:, None])
            U = (C[full, t1] + C[s2, t2] - C[s2, t1])[None, :] + C[s3s][:, n][:, None] - C[s3s][:, t2]
            U = np.where(E <= budget + 1e-6, U, -np.inf)
            k, j = np.unravel_index(np.argmax(U), U.shape)
            if np.isfinite(U[k, j]):
                consider(3, E[k, j], U[k, j], (full, s2, int(s3s[k])), (int(t1[j]), int(t2[j])))
    return best, bits, rate


def suffix_masks(base):
    return {sum(1 << i for i in range(k, len(base))) for k in range(len(base))}


def describe(chain, times, base, bits, rate, args):
    starts = [0] + [t * args.grid for t in times]
    stages = []
    for k, mask in enumerate(chain):
        lay = [base[i] for i in range(len(base)) if bits[mask, i] > 0]
        end = starts[k + 1] if k + 1 < len(starts) else args.steps
        stages.append({"start": starts[k], "end": end, "layers": lay, "b": min(lay),
                       "d": args.n_layers - min(lay), "L": len(lay), "J_step": round(float(rate[mask]), 2)})
    sched = ";".join(f"{s['start']}:{','.join(map(str, s['layers']))}" for s in stages)
    return stages, sched


def is_suffix_chain(chain, base, bits):
    for mask in chain:
        lay = [base[i] for i in range(len(base)) if bits[mask, i] > 0]
        if lay != [l for l in base if l >= min(lay)]:
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description="subset TSC-DP (freezing order chosen by the planner)")
    ap.add_argument("--base", default="spread10")
    ap.add_argument("--n_layers", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--grid", type=int, default=50)
    ap.add_argument("--min_first", type=int, default=1, help="slots the full base set trains at least")
    ap.add_argument("--budget_kj", type=float, default=534.0)
    ap.add_argument("--c0", type=float, default=296.4)
    ap.add_argument("--c_chain", type=float, default=8.56)
    ap.add_argument("--c_port", type=float, default=8.29)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--weights", choices=["equal", "profile"], default="equal")
    ap.add_argument("--profile", default="", help="grad_stats.json (per-step gradient statistics, format in profile_values)")
    ap.add_argument("--bnoise", default="0:5,300:500,1000:2000")
    ap.add_argument("--B", type=float, default=16.0)
    ap.add_argument("--out", default=os.path.join(THIS_DIR, "results", "plan_subset.json"))
    args = ap.parse_args()
    if args.profile:
        args.weights = "profile"
    try:
        check_plan_args(args.steps, args.grid, args.budget_kj, args.min_first)
        check_ledger(args.c0, args.c_chain, args.c_port, args.scale)
        check_value(args.B)
        bnoise_fn(args.bnoise)
        base = parse_layers(args.base, args.n_layers)
        if len(base) > MAX_BASE:
            raise ValueError(f"--base has {len(base)} layers; this exhaustive search takes at most {MAX_BASE} "
                             f"(use tsc_dp.py)")
    except ValueError as e:
        ap.error(str(e))

    n = args.steps // args.grid
    if args.weights == "profile":
        vals, info = profile_values(args.profile, base, n, args.grid)
    else:
        vals, info = equal_values(base, n, args.grid, args.bnoise, args.B), []
    best, bits, rate = solve(base, vals, args)
    res = {"args": vars(args), "base": base, "weights": args.weights, "per_K": {},
           "values": vals.round(6).tolist(), "value_info": info[: 20 * len(base)]}
    print(f"[TSC-SUB] base {base}  budget {args.budget_kj} kJ  weights {args.weights}")
    if args.weights == "profile":
        share = vals.sum(1) / max(vals.sum(), 1e-30)
        print("[TSC-SUB] value share per layer (whole run): " +
              ", ".join(f"{l}:{100 * s:.1f}%" for l, s in zip(base, share)))
    overall = None
    for K in sorted(best):
        (key, chain, times, E, U) = best[K]
        stages, sched = describe(chain, times, base, bits, rate, args)
        suf = is_suffix_chain(chain, base, bits)
        res["per_K"][K] = {"E_kJ": round(E / 1000, 2), "U": float(U), "stages": stages, "schedule": sched,
                           "bottom_first": suf}
        print(f"[TSC-SUB] K={K}: E {E / 1000:.1f} kJ  U {U:.4g}  bottom-first {'yes' if suf else 'NO'}")
        for s in stages:
            print(f"            steps {s['start']:4d}-{s['end']:4d} d={s['d']:2d} L={s['L']:2d} {s['J_step']:.1f} J/step "
                  f"layers {s['layers']}")
        if overall is None or U > overall[0] * (1 + 1e-12) + 1e-30:
            overall = (U, K)
    # best suffix-only plan under the same values (what tsc_dp.py could reach)
    sbest, _, _ = solve(base, vals, args, allowed=suffix_masks(base))
    if sbest:
        (key, chain, times, E, U) = max(sbest.values(), key=lambda v: v[0])
        stages, sched = describe(chain, times, base, bits, rate, args)
        res["best_suffix"] = {"E_kJ": round(E / 1000, 2), "U": float(U), "stages": stages, "schedule": sched}
        print(f"[TSC-SUB] best bottom-first plan under the same values: U {U:.4g}  '{sched}'")
    if overall:
        res["best_K"] = overall[1]
        res["best"] = res["per_K"][overall[1]]
        if "best_suffix" in res:
            res["gain_vs_suffix"] = res["best"]["U"] / max(res["best_suffix"]["U"], 1e-30) - 1
            print(f"[TSC-SUB] value gain of free order over bottom-first: {100 * res['gain_vs_suffix']:+.2f} %")
        print(f"[TSC-SUB] best plan: K={overall[1]}  schedule '{res['best']['schedule']}'")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"[TSC-SUB] wrote {args.out}")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
