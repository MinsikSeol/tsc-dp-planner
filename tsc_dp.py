"""
tsc_dp.py -- TSC-DP (Time-Staircase Commitment DP): exact budgeted planner for "which adapters train, from which
lowest layer, and for how long".  CPU only, stdlib only.  It runs before training and its output is fixed (pre-registered).

Energy ledger (linear fit to measured J/step; the default numbers are for one model, GPU and pipeline, see README):
        J/step = c0 + c_chain * d + c_port * L,   d = N - (lowest trainable layer),  L = #adapted layers.
    The chain term depends on ONE global quantity, the lowest trainable layer, because the backward pass runs from the
    top down to that layer.  A static set that contains layer 1 (d = 31) costs at least ~562 kJ for 1000 steps, so a
    budget below that needs a schedule that changes over time.

Borrowed concept: unit commitment (power systems).  The lowest trainable layer b is the "committed unit".  Its
chain cost c_chain*(N-b) is a running cost paid while it is committed.  Decommitment is irreversible ("minimum
down time = infinity"): b is non-decreasing over time, and the trained set only shrinks (S_{k+1} is a subset of S_k).

Decision: a staircase of at most K stages over a time grid.  Stage k = (start step, b_k).  S_k = {l in base : l >= b_k}.
Energy (exact under the linear ledger):
    E = sum_k tau_k * scale * (c0 + c_chain*(N - b_k) + c_port*|S_k|)      [J]
Utility (proxy, first-order; NOT a theorem):
    U = sum_k sum_{t in stage k} |S_k| * rho(t),   rho(t) = B / (B + B_noise(t))
  rho is the per-step progress ratio of McCandlish et al. (1812.06162; derived for SGD, a heuristic under Adam).
"Best" below means best among these staircases (no layer trains again after it was frozen).
Search: exact DP over (grid slot, b index, stages used).  It keeps Pareto labels (E, U), so there is no Lagrangian
duality gap and the output is the whole budget -> plan frontier.  Constraint: the first stage starts with the full
base set (the lower layers are trained first).

Output: plan.json with the best plan for the budget and every K, the frontier, and the --schedule string for train_tsc.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_layers(spec, n_layers):
    """all | spreadN | topN | comma list of layers and ranges a-b[/step] -> sorted layer numbers in 0..n_layers-1.
    Anything else is refused: an unknown word, a layer that does not exist, a layer given twice, a reversed range."""
    if n_layers < 1:
        raise ValueError(f"the number of layers must be positive (got {n_layers})")
    s = str(spec).strip().lower()
    if s == "all":
        return list(range(n_layers))
    m = re.fullmatch(r"(spread|top)(\d+)", s)
    if m:
        n = int(m.group(2))
        if not 1 <= n <= n_layers:
            raise ValueError(f"layers '{spec}': the count must be 1..{n_layers}")
        if m.group(1) == "top":
            return list(range(n_layers - n, n_layers))
        if n == 1:
            return [n_layers - 1]
        vals = [1 + (n_layers - 2) * i / (n - 1) for i in range(n)]
        out = sorted({int(math.floor(v + 0.5)) for v in vals})
        if len(out) != n:
            raise ValueError(f"layers '{spec}': cannot spread {n} different layers over 1..{n_layers - 1}")
        return out
    out = []
    for item in s.split(","):
        m = re.fullmatch(r"\s*(\d+)(?:-(\d+)(?:/(\d+))?)?\s*", item)
        if not m:
            raise ValueError(f"layers '{spec}': cannot read '{item.strip()}'")
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else a
        step = int(m.group(3)) if m.group(3) else 1
        if b < a or step < 1:
            raise ValueError(f"layers '{spec}': bad range '{item.strip()}'")
        if b >= n_layers:
            raise ValueError(f"layers '{spec}': layer {b} does not exist (0..{n_layers - 1})")
        out += range(a, b + 1, step)
    if len(set(out)) != len(out):
        raise ValueError(f"layers '{spec}': a layer is given twice")
    return sorted(out)


def check_ledger(c0, c_chain, c_port, scale=1.0):
    """Every step must cost a positive, finite energy, and training more must never cost less."""
    for name, v, low_ok in (("c0", c0, False), ("c_chain", c_chain, True), ("c_port", c_port, True),
                            ("scale", scale, False)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 or (v == 0 and not low_ok):
            raise ValueError(f"{name} must be a finite number {'>= 0' if low_ok else '> 0'} (got {v})")


def bnoise_fn(spec):
    """'0:5,300:500,1000:2000' -> log-linear interpolation of B_noise(t)."""
    pts = sorted((float(a), float(b)) for a, b in (x.split(":") for x in spec.split(",") if x.strip()))
    if not pts or any(not (math.isfinite(t) and math.isfinite(v) and v > 0) for t, v in pts):
        raise ValueError(f"--bnoise '{spec}': needs step:value pairs with values > 0")

    def f(t):
        if t <= pts[0][0]:
            return pts[0][1]
        for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
            if t <= t1:
                w = (t - t0) / max(t1 - t0, 1e-9)
                return math.exp(math.log(v0) + w * (math.log(v1) - math.log(v0)))
        return pts[-1][1]
    return f


def check_plan_args(steps, grid, budget_kj, min_first=1, K=1):
    """Planner inputs.  A run whose length is not a whole number of grid slots is refused: its last steps would be
    trained but not costed."""
    for name, v in (("--steps", steps), ("--grid", grid), ("--min_first", min_first), ("--K", K)):
        if int(v) != v or v < 1:
            raise ValueError(f"{name} must be a positive integer (got {v})")
    if steps % grid:
        raise ValueError(f"--steps must be a multiple of --grid (got {steps} and {grid})")
    if not (math.isfinite(budget_kj) and budget_kj > 0):
        raise ValueError(f"--budget_kj must be a positive number (got {budget_kj})")


def check_value(B):
    if not (math.isfinite(B) and B > 0):
        raise ValueError(f"--B must be a positive number (got {B})")


def rate(args, base, b):
    S = [l for l in base if l >= b]
    d = args.n_layers - min(S) if S else 0
    return args.scale * (args.c0 + args.c_chain * d + args.c_port * len(S)), S, d


def plan_energy(args, base, stages):
    """stages: [(start_step, b)], first start 0 -> (energy kJ, per-stage list)."""
    out, E = [], 0.0
    for k, (s, b) in enumerate(stages):
        e = stages[k + 1][0] if k + 1 < len(stages) else args.steps
        r, S, d = rate(args, base, b)
        E += (e - s) * r
        out.append({"start": s, "end": e, "b": min(S), "layers": S, "d": d, "L": len(S), "J_step": round(r, 2)})
    return E / 1000.0, out


def plan_utility(args, base, stages, rho):
    U = 0.0
    for k, (s, b) in enumerate(stages):
        e = stages[k + 1][0] if k + 1 < len(stages) else args.steps
        n = len([l for l in base if l >= b])
        U += n * sum(rho(t) for t in range(s, e))
    return U


def solve(args, base, rho, K):
    """Exact DP.  Labels: state (slot, j, k) -> Pareto list of (E_J, U, stages)."""
    G = args.grid
    check_plan_args(args.steps, G, args.budget_kj, K=K)
    n_slots = args.steps // G
    bs = list(base)                       # b candidates = base layers, ascending
    rates = [rate(args, base, b)[0] for b in bs]
    nS = [len([l for l in base if l >= b]) for b in bs]
    slot_rho = [sum(rho(t) for t in range(i * G, (i + 1) * G)) for i in range(n_slots)]
    budget = args.budget_kj * 1000.0

    def prune(labels):
        labels.sort(key=lambda x: (x[0], -x[1]))
        out, best_u = [], -1.0
        for lab in labels:
            if lab[1] > best_u + 1e-12:
                out.append(lab)
                best_u = lab[1]
        return out

    # slot 0 must use j = 0 (full base set: lower anchors present)
    cur = {(0, 1): [(rates[0] * G, nS[0] * slot_rho[0], ((0, bs[0]),))]}
    for i in range(1, n_slots):
        nxt = {}
        for (j, k), labs in cur.items():
            for j2 in range(j, len(bs)):
                k2 = k + (1 if j2 != j else 0)
                if k2 > K:
                    continue
                for E, U, st in labs:
                    E2 = E + rates[j2] * G
                    if E2 - budget > 1e-6 and not args.keep_infeasible:
                        # Energy only grows, so this label can never become feasible.
                        continue
                    st2 = st if j2 == j else st + ((i * G, bs[j2]),)
                    nxt.setdefault((j2, k2), []).append((E2, U + nS[j2] * slot_rho[i], st2))
        cur = {key: prune(v) for key, v in nxt.items()}
    final = prune([lab for labs in cur.values() for lab in labs])
    return final


def main():
    ap = argparse.ArgumentParser(description="TSC-DP planner")
    ap.add_argument("--base", default="spread10", help="stage-1 adapter layers (must contain the lower anchors)")
    ap.add_argument("--n_layers", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--grid", type=int, default=50)
    ap.add_argument("--K", type=int, default=3, help="max stages")
    ap.add_argument("--budget_kj", type=float, default=534.0)
    ap.add_argument("--c0", type=float, default=296.4)
    ap.add_argument("--c_chain", type=float, default=8.56)
    ap.add_argument("--c_port", type=float, default=8.29)
    ap.add_argument("--scale", type=float, default=1.0, help="ledger calibration (1.0 = formula, conservative)")
    ap.add_argument("--bnoise", default="0:5,300:500,1000:2000",
                    help="B_noise(t) knots (an assumption, not a measurement)")
    ap.add_argument("--B", type=float, default=16.0)
    ap.add_argument("--keep_infeasible", action="store_true")
    ap.add_argument("--out", default=os.path.join(THIS_DIR, "results", "plan.json"))
    args = ap.parse_args()

    try:
        check_plan_args(args.steps, args.grid, args.budget_kj, K=args.K)
        check_ledger(args.c0, args.c_chain, args.c_port, args.scale)
        check_value(args.B)
        base = parse_layers(args.base, args.n_layers)
        bn = bnoise_fn(args.bnoise)
    except ValueError as e:
        ap.error(str(e))
    rho = lambda t: args.B / (args.B + bn(t))  # noqa: E731
    res = {"args": vars(args), "base": base, "per_K": {}}
    print(f"[TSC-DP] base {base}  budget {args.budget_kj} kJ  grid {args.grid}  ledger "
          f"{args.scale}*({args.c0} + {args.c_chain} d + {args.c_port} L)")
    st_E, _ = plan_energy(args, base, [(0, base[0])])
    print(f"[TSC-DP] static base (K=1) = {st_E:.1f} kJ  -> {'feasible' if st_E <= args.budget_kj else 'INFEASIBLE'}")
    best_overall = None
    for K in range(1, args.K + 1):
        final = solve(args, base, rho, K)
        feas = [x for x in final if x[0] <= args.budget_kj * 1000 + 1e-6]
        if not feas:
            print(f"[TSC-DP] K={K}: no feasible plan")
            res["per_K"][K] = None
            continue
        E, U, st = max(feas, key=lambda x: (x[1], -x[0]))
        Ek, stages = plan_energy(args, base, list(st))
        sched = schedule_string(stages)
        res["per_K"][K] = {"E_kJ": round(Ek, 2), "U": round(U, 3), "stages": stages, "schedule": sched,
                           "frontier": [[round(e / 1000, 2), round(u, 3)] for e, u, _ in final]}
        print(f"[TSC-DP] K={K}: E {Ek:.1f} kJ  U {U:.2f}")
        for s in stages:
            print(f"           steps {s['start']:4d}-{s['end']:4d}  b={s['b']:2d} d={s['d']:2d} L={s['L']:2d} "
                  f"{s['J_step']:.1f} J/step  layers {s['layers']}")
        print(f"           --schedule '{sched}'")
        if best_overall is None or U > best_overall[0] + 1e-9:
            best_overall = (U, K)
    if best_overall:
        res["best_K"] = best_overall[1]
        res["best"] = res["per_K"][best_overall[1]]
        print(f"[TSC-DP] best plan: K={best_overall[1]}  schedule '{res['best']['schedule']}'")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"[TSC-DP] wrote {args.out}")
    return 0 if best_overall else 1


def schedule_string(stages):
    return ";".join(f"{s['start']}:{','.join(str(l) for l in s['layers'])}" for s in stages)


if __name__ == "__main__":
    sys.exit(main())
