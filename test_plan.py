"""
test_plan.py -- planner and plan-file checks.  CPU only, needs numpy, no PyTorch.
  [1] inputs: wrong step counts, costs that are not finite and positive, and wrong layer numbers are refused
  [2] tsc_dp.py finds the same optimum as a brute-force search over all staircases (random ledgers and budgets)
  [3] tsc_subset.py finds the same optimum as a brute-force search over all shrinking subsets
  [4] the default plan is the published one (533.76 kJ) for tsc_dp.py and tsc_subset.py
  [5] plan files: a good file loads; wrong steps / layers / segment / energy / budget / order are refused
Run: python test_plan.py   (exit code 0 = all pass)
"""
import argparse
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tsc_dp  # noqa: E402
import tsc_subset  # noqa: E402
from tsc_plan_io import PlanError, load_plan  # noqa: E402

DP3 = "0:1,4,8,11,14,18,21,24,28,31;650:28,31;800:31"
BAD = [["--steps", "125"], ["--steps", "30"], ["--grid", "0"], ["--steps", "-50"], ["--budget_kj", "nan"],
       ["--scale", "nan"], ["--scale", "-1"], ["--scale", "0"], ["--scale", "inf"], ["--c0", "nan"], ["--c0", "-1"],
       ["--c_chain", "-5"], ["--c_port", "nan"], ["--B", "0"], ["--bnoise", "0:-5"], ["--n_layers", "0"],
       ["--base", "1,99"], ["--base", "spread0"], ["--base", "spread99"], ["--base", "top0"], ["--base", "5-2"],
       ["--base", "1,1"], ["--base", "1,,4"], ["--base", "1;4"], ["--base", "abc"], ["--base", ""], ["--base=-1,4"]]
bad = []


def check(name, ok, note=""):
    print(f"[test_plan] {name}: {'PASS' if ok else 'FAIL'} {note}")
    if not ok:
        bad.append(name)


def run(*a):
    return subprocess.run([sys.executable, *a], cwd=HERE, capture_output=True, text=True)


def brute(base, n, K, energy, value, budget):
    """best value over all chains of at most K stages; energy(S), value(S, slot); chains = lists of shrinking sets"""
    best = -np.inf
    subsets = [c for r in range(1, len(base) + 1) for c in itertools.combinations(base, r)]
    full = tuple(base)

    def rec(chain, cuts):
        nonlocal best
        ends = cuts[1:] + [n]
        E = sum((e - s) * energy(S) for S, s, e in zip(chain, cuts, ends))
        if E <= budget + 1e-6:
            best = max(best, sum(value(S, i) for S, s, e in zip(chain, cuts, ends) for i in range(s, e)))
        if len(chain) < K:
            for S in subsets:
                if set(S) < set(chain[-1]) and allowed(S):
                    for t in range(cuts[-1] + 1, n):
                        rec(chain + [S], cuts + [t])
    allowed = brute.allowed
    rec([full], [0])
    return best


def main():
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "p.json")
        cmds = {"tsc_dp.py": [], "tsc_subset.py": []}
        for f, extra in cmds.items():
            r = [run(f, *extra, *x, "--out", out) for x in
                 BAD]
            miss = [x for x, y in zip(BAD, r) if y.returncode != 2 or "error:" not in y.stderr or "Traceback" in y.stderr]
            check(f"[1] {f} refuses {len(BAD)} bad inputs", not miss and not os.path.exists(out), str(miss or ""))

        rng = random.Random(0)
        n_ok = n_all = m_ok = 0
        for _ in range(60):
            N = rng.randint(4, 8)
            base = sorted(rng.sample(range(N), rng.randint(2, 4)))
            n, K = rng.randint(2, 6), rng.randint(1, 3)
            a = argparse.Namespace(n_layers=N, steps=n * 10, grid=10, min_first=1, scale=1.0, keep_infeasible=False,
                                   c0=rng.uniform(1, 300), c_chain=rng.uniform(0, 20), c_port=rng.uniform(0, 20))
            hi = tsc_dp.rate(a, base, base[0])[0] * a.steps
            lo = tsc_dp.rate(a, base, base[-1])[0] * a.steps
            a.budget_kj = rng.uniform(0.95 * lo, 1.05 * hi) / 1000
            slot = [rng.uniform(0.01, 1) for _ in range(n)]
            en = lambda S: a.grid * (a.c0 + a.c_chain * (N - min(S)) + a.c_port * len(S))  # noqa: E731
            brute.allowed = lambda S: list(S) == [l for l in base if l >= min(S)]
            b = brute(base, n, K, en, lambda S, i: len(S) * slot[i] * a.grid, a.budget_kj * 1000)
            lab = [x for x in tsc_dp.solve(a, base, lambda t: slot[t // 10], K) if x[0] <= a.budget_kj * 1000 + 1e-6]
            d = max((x[1] for x in lab), default=-np.inf)
            n_all += 1
            n_ok += (d == b) or abs(d - b) < 1e-9
            vals = np.array([[rng.uniform(0, 1) for _ in range(n)] for _ in base])
            brute.allowed = lambda S: True
            b = brute(base, n, 3, en, lambda S, i: sum(vals[base.index(l), i] for l in S), a.budget_kj * 1000)
            sol = tsc_subset.solve(base, vals, a)[0]
            d = max((v[4] for v in sol.values()), default=-np.inf)
            m_ok += (d == b) or abs(d - b) < 1e-9
        check("[2] tsc_dp.py = brute force", n_ok == n_all, f"({n_ok}/{n_all})")
        check("[3] tsc_subset.py = brute force", m_ok == n_all, f"({m_ok}/{n_all})")

        for f in ("tsc_dp.py", "tsc_subset.py"):
            r = run(f, "--out", out)
            p = load_plan(out, 1000, 32, 50)
            check(f"[4] {f} default plan", r.returncode == 0 and p["schedule"] == DP3 and abs(p["E_kJ"] - 533.762) < 5e-3,
                  f"({p['E_kJ']:.3f} kJ)")

        good = json.load(open(out))

        def refused(change, **kw):
            d = json.loads(json.dumps(good))
            change(d)
            with open(out, "w") as f:
                json.dump(d, f)
            try:
                load_plan(out, **dict(dict(steps=1000, n_layers=32, seg=50), **kw))
            except PlanError:
                return True
            return False
        same = lambda d: None  # noqa: E731
        check("[5] unchanged file accepted", not refused(same))
        cases = {"steps": refused(same, steps=500), "layers": refused(same, n_layers=40), "segment": refused(same, seg=40),
                 "energy": refused(lambda d: d["best"].update(schedule=DP3.replace("650", "700"))),
                 "budget": refused(lambda d: d["args"].update(budget_kj=500.0)),
                 "order": refused(lambda d: d["best"].update(schedule="0:28,31;650:1,31", E_kJ=None)),
                 "scale nan": refused(lambda d: (d["args"].update(scale=float("nan")), d["best"].update(E_kJ=float("nan")))),
                 "scale -1": refused(lambda d: (d["args"].update(scale=-1.0), d["best"].update(E_kJ=-533.762))),
                 "E nan": refused(lambda d: d["best"].update(E_kJ=float("nan"))),
                 "text cost": refused(lambda d: d["args"].update(c0="296.4")),
                 "layer 99": refused(lambda d: d["best"].update(schedule=DP3 + ",99")),
                 "no best": refused(lambda d: d.pop("best"))}
        check("[5] wrong files refused", all(cases.values()), str([k for k, v in cases.items() if not v] or ""))
        r = run("tsc_plan_io.py", out, "--steps", "1000", "--seg", "50")
        check("[5] CLI: bad file -> exit 1, nothing on stdout", r.returncode == 1 and not r.stdout)
    print("[test_plan] " + ("all checks passed" if not bad else f"FAILED: {bad}"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
