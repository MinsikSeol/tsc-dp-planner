"""
tsc_plan_io.py -- read a plan JSON written by tsc_dp.py / tsc_subset.py and check it before training.
Stdlib only.

Checks (any failure raises PlanError):
  * the file holds a best plan and the arguments it was planned with;
  * steps / n_layers / segment length are the ones the training run will use;
  * the schedule parses, starts at step 0, only shrinks, and every stage starts on the grid;
  * the energy recomputed here from the schedule agrees with the energy stored in the file and is within the budget.

CLI (for job scripts): prints the schedule string and nothing else on stdout.
  python tsc_plan_io.py plan.json --steps 1000 --seg 50 [--n_layers 32]
"""

from __future__ import annotations

import argparse
import json
import math
import sys

from tsc_dp import check_ledger, check_plan_args, parse_layers

LEDGER_KEYS = ("c0", "c_chain", "c_port")


class PlanError(ValueError):
    pass


def split_schedule(spec, n_layers):
    """'0:1,4,31;650:31' -> [(0, [1, 4, 31]), (650, [31])]  (torch-free twin of tsc_core.parse_schedule)."""
    out = []
    try:
        for part in (p.strip() for p in spec.split(";")):
            if part:
                s, layers = part.split(":", 1)
                out.append((int(s), parse_layers(layers, n_layers)))
    except (ValueError, AttributeError, TypeError) as e:
        raise PlanError(f"cannot read the schedule {spec!r}: {e}") from None
    if not out or out[0][0] != 0:
        raise PlanError("the schedule must start at step 0")
    if any(not layers for _, layers in out):
        raise PlanError("a stage has no valid layer")
    for (s0, a), (s1, b) in zip(out, out[1:]):
        if s1 <= s0:
            raise PlanError("stage start steps must increase")
        if not set(b) <= set(a):
            raise PlanError(f"stage at step {s1} trains layers that were already frozen")
    return out


def schedule_energy_kj(stages, steps, n_layers, c0, c_chain, c_port, scale=1.0):
    E = 0.0
    for k, (s, layers) in enumerate(stages):
        e = stages[k + 1][0] if k + 1 < len(stages) else steps
        E += (e - s) * scale * (c0 + c_chain * (n_layers - min(layers)) + c_port * len(layers))
    return E / 1000.0


def load_plan(path, steps=None, n_layers=None, seg=None):
    """-> {"schedule", "E_kJ", "budget_kj", "ledger": "c0,c_chain,c_port", "scale", "steps", "grid", "n_layers"}"""
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError) as e:
        raise PlanError(f"cannot read the plan file {path}: {e}") from None
    a = d.get("args") if isinstance(d, dict) else None
    best = d.get("best") if isinstance(d, dict) else None
    if not isinstance(a, dict) or not isinstance(best, dict) or "schedule" not in best:
        raise PlanError(f"{path} holds no best plan (did the planner report 'no feasible plan'?)")
    N = a.get("n_layers")
    need = ("steps", "grid", "budget_kj") + LEDGER_KEYS
    miss = [k for k in need if a.get(k) is None] + ([] if N else ["n_layers"])
    if miss:
        raise PlanError(f"{path} lacks {miss}")
    scale = a.get("scale", 1.0)
    try:
        check_plan_args(a["steps"], a["grid"], a["budget_kj"])
        check_ledger(*(a[k] for k in LEDGER_KEYS), scale)
    except (ValueError, TypeError) as e:
        raise PlanError(f"{path}: {e}") from None
    if steps is not None and a["steps"] != steps:
        raise PlanError(f"the plan is for {a['steps']} steps but the run has {steps}")
    if n_layers is not None and N != n_layers:
        raise PlanError(f"the plan is for {N} layers but the model has {n_layers}")
    stages = split_schedule(best["schedule"], N)
    if any(s >= a["steps"] for s, _ in stages):
        raise PlanError("a stage starts at or after the last step")
    for name, g in (("the plan grid", a["grid"]), ("--seg", seg)):
        if g and any(s % g for s, _ in stages):
            raise PlanError(f"stage starts must be multiples of {name} ({g})")
    E = schedule_energy_kj(stages, a["steps"], N, *(a[k] for k in LEDGER_KEYS), scale=scale)
    said = best.get("E_kJ")
    if not isinstance(said, (int, float)) or not math.isfinite(said) or not abs(E - said) <= 0.011:   # 2 decimals
        raise PlanError(f"the schedule costs {E:.2f} kJ but the file says {said} kJ")
    if not 0 < E <= a["budget_kj"] + 1e-6:
        raise PlanError(f"the schedule costs {E:.2f} kJ, over the budget of {a['budget_kj']} kJ")
    return {"schedule": best["schedule"], "E_kJ": E, "budget_kj": a["budget_kj"], "scale": scale,
            "ledger": ",".join(repr(float(a[k]) * scale) for k in LEDGER_KEYS),
            "steps": a["steps"], "grid": a["grid"], "n_layers": N}


def main():
    ap = argparse.ArgumentParser(description="check a plan JSON and print its schedule")
    ap.add_argument("plan")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seg", type=int, default=None)
    ap.add_argument("--n_layers", type=int, default=None)
    a = ap.parse_args()
    try:
        p = load_plan(a.plan, a.steps, a.n_layers, a.seg)
    except PlanError as e:
        print(f"[TSC-PLAN] {e}", file=sys.stderr)
        return 1
    print(f"[TSC-PLAN] {a.plan}: {p['E_kJ']:.3f} kJ <= {p['budget_kj']} kJ", file=sys.stderr)
    print(p["schedule"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
