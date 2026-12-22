"""
train_tsc.py -- LoRA fine-tuning that follows a TSC-DP schedule: adapters that leave the trained set are frozen and are
not trained again.

  * all linears get LoRA first; adapters outside the first stage are removed;
  * at each stage start the leaving adapters are frozen; in merge mode (default) they are also merged into the frozen
    weight.  The optimizer is not rebuilt: frozen parameters have grad None, so AdamW and the clip skip them.  The
    learning-rate schedule, the data order and the number of steps do not change;
  * energy is measured in segments of --seg steps.  Every stage starts on a segment boundary, so the measured J/step of
    a stage can be compared with the ledger.  The evaluation is not part of the training energy;
  * SIGINT / SIGTERM: training stops after the current step and the results so far are written, without DONE.

Needs an NVIDIA GPU, torch, transformers, datasets and pynvml (README).
Output: <outdir>/tsc_result.json, a '[TSC] summary' line, DONE.
"""

from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import random
import shutil
import signal
import sys
import time

import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)
from tsc_core import Committer, DepthProbe, parse_schedule  # noqa: E402
from tsc_dp import check_ledger, parse_layers  # noqa: E402
from tsc_plan_io import PlanError, load_plan  # noqa: E402


class StopFlag:
    """SIGINT / SIGTERM -> stop at the next step boundary and still write the results.

    arm() must be called after the power monitor has started: a monitor that installs its own handler would otherwise
    end the process before the results are written.  Installing a handler explicitly is also needed because bash starts
    background jobs of a script with SIGINT ignored, and Python then never raises
    KeyboardInterrupt.  A second signal ends the process at once."""

    def __init__(self):
        self.signum = None

    def __bool__(self):
        return self.signum is not None

    def _on(self, signum, frame):
        if self.signum is not None:
            os._exit(128 + signum)
        self.signum = signum
        os.write(2, f"[TSC] signal {signum}: stopping after the current step\n".encode())

    def arm(self):
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, self._on)


def write_json(path, obj, **kw):
    """Write to a temporary file, then rename: an interrupted write never leaves half a file."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, **kw)
    os.replace(tmp, path)


def check_clean(outdir):
    """--clean removes a whole folder: refuse folders that cannot be a run folder."""
    real = os.path.realpath(outdir)
    keep = [os.path.realpath(p) for p in (THIS_DIR, os.getcwd(), os.path.expanduser("~"))]
    if any(k == real or k.startswith(real.rstrip(os.sep) + os.sep) for k in keep):
        raise ValueError(f"--clean refuses to delete {real}")
    if os.path.islink(outdir) or (os.path.exists(outdir) and not os.path.isdir(outdir)):
        raise ValueError(f"--clean: {outdir} is not a plain folder")
    known = ("tsc_result.json", "run_args.json", "DONE")
    if os.path.isdir(outdir) and os.listdir(outdir) and not any(os.path.exists(os.path.join(outdir, k)) for k in known) \
            and os.path.basename(os.path.dirname(real)) != "runs":
        raise ValueError(f"--clean: {outdir} does not look like a run folder")


def ledger(spec, n_layers, layers):
    c0, cc, cp = (float(x) for x in spec.split(","))
    d = n_layers - min(layers)
    return c0 + cc * d + cp * len(layers), d


@torch.no_grad()
def eval_csqa(model, tok, device, max_len, n=0, log=print, stop=None):
    from tsc_data import build_examples, letter_ids, pick_answer
    exs = build_examples(tok, "validation", max_len=max_len, n=n)
    idx = torch.tensor(letter_ids(tok), device=device)
    model.eval()
    ok = 0
    for e in exs:
        if stop:
            log("[TSC] evaluation stopped by a signal")
            return None, 0
        ids = torch.tensor([e["ids"]], device=device)
        lg = model(input_ids=ids).logits[0, -1].float()
        ok += int(pick_answer(lg[idx].tolist(), e["labels"]) == e["y"])
    acc = ok / max(len(exs), 1)
    log(f"[TSC] CSQA validation acc {acc:.4f} ({ok}/{len(exs)})")
    return acc, len(exs)


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def escape_step(losses, win=50, thr=1.3, stay=1.45):
    """First optimizer step t where the trailing-`win` mean loss < thr and it stays < stay afterwards."""
    if len(losses) < win:
        return None
    tr = [sum(losses[i - win + 1:i + 1]) / win for i in range(win - 1, len(losses))]
    for k, v in enumerate(tr):
        if v < thr and all(x < stay for x in tr[k:]):
            return k + win - 1
    return None


class OldRun:
    """--clean: the old run folder is moved aside to '<outdir>.old-<pid>'.
      new run fails before it has a result (no memory, missing model, ...)   -> the old folder is put back
      new run is stopped by a signal, or fails after its result was written  -> both folders stay
      new run finishes (DONE)                                                -> the old folder is deleted"""

    def __init__(self, outdir):
        self.outdir, self.old = outdir, f"{outdir}.old-{os.getpid()}"
        if os.path.exists(self.old):
            raise ValueError(f"--clean: {self.old} exists already")
        os.rename(outdir, self.old)
        atexit.register(self.restore)

    def restore(self):
        if self.old and os.path.exists(self.old):
            shutil.rmtree(self.outdir, ignore_errors=True)
            os.rename(self.old, self.outdir)
            print(f"[TSC] the run failed before it had a result: the old {self.outdir} is back", flush=True)
        self.old = None

    def keep(self):
        """the new run has a result: from now on do not put the old folder back"""
        self.kept, self.old = self.old, None
        print(f"[TSC] the old run stays in {self.kept} until this run is DONE", flush=True)

    def drop(self):
        shutil.rmtree(self.kept, ignore_errors=True)


def check_args(a):
    for k in ("max_steps", "seg", "grad_accum", "lora_r", "lora_alpha", "max_len"):
        if getattr(a, k) < 1:
            raise ValueError(f"--{k} must be a positive integer (got {getattr(a, k)})")
    if not (math.isfinite(a.lr) and a.lr > 0):
        raise ValueError(f"--lr must be a positive number (got {a.lr})")
    if not 0 <= a.lora_dropout < 1:
        raise ValueError(f"--lora_dropout must be in [0, 1) (got {a.lora_dropout})")
    if a.warmup_steps < 0 or a.eval_n < -1 or not 0 <= a.seed < 2 ** 32 or a.save_ckpt not in (0, 1):
        raise ValueError("need --warmup_steps >= 0, --eval_n >= -1, 0 <= --seed < 2^32, --save_ckpt 0 or 1")


def main():
    ap = argparse.ArgumentParser(description="LoRA + TSC-DP staircase")
    ap.add_argument("--model", type=str, default="meta-llama/Llama-2-7b-hf")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--schedule", type=str, default="", help="'0:spread10;650:28,31;800:31'")
    src.add_argument("--plan_json", type=str, default="",
                     help="plan file of tsc_dp.py / tsc_subset.py; checked against --max_steps, --seg "
                          "and the model, then its best schedule and its ledger are used")
    ap.add_argument("--freeze_mode", type=str, default="merge", choices=["merge", "keep"])
    ap.add_argument("--lora_targets", type=str, default="all", choices=["all", "attn", "mlp"])
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--warmup_steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seg", type=int, default=50)
    ap.add_argument("--ledger", type=str, default="",
                    help="c0,c_chain,c_port (default: the plan's with --plan_json, else 296.4,8.56,8.29 "
                         "= LLaMA-2-7B, README)")
    ap.add_argument("--eval_n", type=int, default=0, help="0 = full validation, -1 = skip (local tests)")
    ap.add_argument("--save_ckpt", type=int, default=1)
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()
    try:
        check_args(args)
    except ValueError as e:
        ap.error(str(e))
    for sg_ in (signal.SIGINT, signal.SIGTERM):            # before training a signal simply ends the run
        signal.signal(sg_, signal.default_int_handler)

    from tsc_data import build_data_loader  # noqa: E402  (needs torch, transformers, datasets, pynvml)
    from tsc_lora import decoder_layers, load_model, merge_lora  # noqa: E402
    from tsc_power import PowerMonitor, print_energy_segment  # noqa: E402
    from transformers import AutoConfig, get_linear_schedule_with_warmup  # noqa: E402

    set_seed(args.seed)
    outdir = os.path.abspath(args.outdir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_layers = AutoConfig.from_pretrained(args.model).num_hidden_layers
    # Every input check comes before --clean.
    if args.plan_json:
        try:
            plan = load_plan(args.plan_json, steps=args.max_steps, n_layers=n_layers, seg=args.seg)
        except PlanError as e:
            raise SystemExit(f"[TSC] --plan_json: {e}")
        args.schedule = plan["schedule"]
        args.ledger = args.ledger or plan["ledger"]
        print(f"[TSC] plan {args.plan_json}: {plan['E_kJ']:.1f} kJ, budget {plan['budget_kj']} kJ", flush=True)
    args.ledger = args.ledger or "296.4,8.56,8.29"
    led = [float(x) for x in args.ledger.split(",")]
    if len(led) != 3:
        raise ValueError("--ledger takes three numbers: c0,c_chain,c_port")
    check_ledger(*led)
    sched = parse_schedule(args.schedule, n_layers, parse_layers)
    if any(s % args.seg for s, _ in sched):
        raise ValueError(f"stage starts must be multiples of --seg {args.seg}")
    if sched[-1][0] >= args.max_steps:
        raise ValueError(f"the last stage starts at step {sched[-1][0]}, but the run has {args.max_steps} steps")
    old_run = None
    if args.clean:
        check_clean(outdir)
        if os.path.exists(outdir):
            old_run = OldRun(outdir)
    os.makedirs(outdir, exist_ok=True)
    write_json(os.path.join(outdir, "run_args.json"), vars(args), indent=1)
    model, tok, L, bank = load_model(args.model, sched[0][1], args.lora_r, args.lora_alpha, args.lora_dropout,
                                     args.lora_targets, device)
    com = Committer(bank, sched, mode=args.freeze_mode, log=lambda m: print(m, flush=True))
    pred = []
    for k, (s, lay) in enumerate(sched):
        e = sched[k + 1][0] if k + 1 < len(sched) else args.max_steps
        r, d = ledger(args.ledger, L, lay)
        pred.append({"start": s, "end": e, "layers": lay, "d": d, "L": len(lay),
                     "J_step_pred": r})
    pred_kJ = sum((p["end"] - p["start"]) * p["J_step_pred"] for p in pred) / 1000
    print(f"[TSC] model={args.model} schedule='{args.schedule}' mode={args.freeze_mode} seed={args.seed} lr={args.lr} "
          f"ledger-predicted {pred_kJ:.1f} kJ", flush=True)
    for p in pred:
        print(f"[TSC]   stage {p['start']:4d}-{p['end']:4d} layers {p['layers']} d={p['d']} L={p['L']} "
              f"pred {p['J_step_pred']:.1f} J/step", flush=True)

    loader = build_data_loader(tok, args.max_len, 1)
    model.train()
    monitor = PowerMonitor(device_index=0)
    res = {"args": vars(args), "L": L, "schedule": [[s, l] for s, l in sched], "pred_stages": pred, "pred_kJ": pred_kJ}
    it = [iter(loader)]

    def next_batch():
        try:
            b = next(it[0])
        except StopIteration:
            it[0] = iter(loader)
            b = next(it[0])
        return {k: v.to(device) for k, v in b.items()}

    params = bank.params()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    lr_sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=args.warmup_steps, num_training_steps=args.max_steps)
    seg_J, seg_s, seg_rng, step_loss, probes = [], [], [], [], []
    t0 = time.time()
    interrupted = False
    stop = StopFlag()
    with monitor.monitor_step("total_training"):
        monitor.mark_segment_start(f"seg_0-{args.seg}", 0, meta={"phase": "train"})
        stop.arm()                                         # after the monitor: its own handler must not win
        ts = time.time()
        try:
            for step in range(args.max_steps):
                new_stage = com.apply(step) or step == 0
                opt.zero_grad(set_to_none=True)
                ls = 0.0
                for m in range(args.grad_accum):
                    b = next_batch()
                    if new_stage and m == 0:
                        with DepthProbe(decoder_layers(model)) as pr:
                            loss = model(**b).loss / args.grad_accum
                        dpt, on = pr.depth()
                        probes.append({"step": step, "depth": dpt, "lowest_grad_layer": min(on) if on else None})
                        print(f"[TSC] step {step}: backward graph depth {dpt} (layers {on[0] if on else '-'}..), "
                              f"trainable tensors {sum(int(p.requires_grad) for p in params)}", flush=True)
                    else:
                        loss = model(**b).loss / args.grad_accum
                    loss.backward()
                    ls += loss.item()
                step_loss.append(ls)
                torch.nn.utils.clip_grad_norm_([p for p in params if p.requires_grad], max_norm=1.0)
                opt.step()
                lr_sched.step()
                done = step + 1
                if done % 10 == 0:
                    print(f"[TSC] Opt {done}/{args.max_steps} | loss {ls:.4f} | t={time.time() - ts:.0f}s", flush=True)
                if stop and done < args.max_steps:         # the open segment is closed below, with the steps it has
                    interrupted = True
                    print(f"[TSC] stopped by signal {stop.signum} after step {done}: result written without DONE",
                          flush=True)
                    break
                if done % args.seg == 1 or done == 1:
                    monitor.mark_first_step_done()
                if done % args.seg == 0 and done < args.max_steps:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    monitor.mark_segment_end(done)
                    print_energy_segment(monitor)
                    sg = monitor._segments[-1]
                    seg_J.append(sg.energy_counter_j if sg.energy_counter_j else sg.energy_j)
                    seg_s.append(time.time() - ts if not seg_s else time.time() - ts - sum(seg_s))
                    seg_rng.append([done - args.seg, done])
                    monitor.mark_segment_start(f"seg_{done}-{min(done + args.seg, args.max_steps)}", done,
                                               meta={"phase": "train"})
        except KeyboardInterrupt:
            interrupted = True
            print("[TSC] KeyboardInterrupt: result written without DONE", flush=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        monitor.mark_segment_end(len(step_loss))
        print_energy_segment(monitor)
        sg = monitor._segments[-1]
        seg_J.append(sg.energy_counter_j if sg.energy_counter_j else sg.energy_j)
        seg_s.append(time.time() - ts - sum(seg_s))
        seg_rng.append([seg_rng[-1][1] if seg_rng else 0, len(step_loss)])
    train_J, train_s = sum(seg_J), time.time() - ts

    stages = []
    for p in pred:
        J = sum(j for j, (a, b) in zip(seg_J, seg_rng) if a >= p["start"] and b <= p["end"])
        n = sum(b - a for a, b in seg_rng if a >= p["start"] and b <= p["end"])
        st = dict(p, J=J, steps=n, J_step=J / n if n else None)
        st["err"] = (st["J_step"] / p["J_step_pred"] - 1) if n else None
        stages.append(st)
        if n:
            print(f"[TSC] stage {p['start']:4d}-{p['end']:4d}: measured {st['J_step']:.1f} J/step vs ledger "
                  f"{p['J_step_pred']:.1f} ({100 * st['err']:+.1f} %)", flush=True)
    res.update(train_J=train_J, train_kJ=train_J / 1000, train_s=train_s, seg_J=seg_J, seg_s=seg_s, seg_rng=seg_rng,
               stages=stages, step_loss=step_loss, escape=escape_step(step_loss), events=com.events,
               probes=probes,
               ledger_err_total=(train_J / 1000) / pred_kJ - 1 if not interrupted else None,
               interrupted=interrupted, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")

    # First copy of the result, before the merge and the evaluation, marked interrupted (the collectors skip it).
    # A run that ends well overwrites it below.
    write_json(os.path.join(outdir, "tsc_result.json"),
               dict(res, interrupted=True, phase="interrupted" if interrupted else "trained, not evaluated"), indent=1)
    if old_run is not None:
        old_run.keep()

    merge_lora(model)
    if not interrupted and args.eval_n >= 0:
        acc, n_eval = eval_csqa(model, tok, device, args.max_len, args.eval_n, log=lambda m: print(m, flush=True),
                               stop=stop)
        if acc is None:
            interrupted = res["interrupted"] = True
        else:
            res.update(acc=acc, n_eval=n_eval)
    write_json(os.path.join(outdir, "tsc_result.json"), res, indent=1)
    print(f"[TSC] summary schedule='{args.schedule}' mode={args.freeze_mode} seed={args.seed} lr={args.lr} "
          f"train_kJ={train_J / 1000:.1f} pred_kJ={pred_kJ:.1f} err={100 * ((train_J / 1000) / pred_kJ - 1):+.1f}% "
          f"acc={res.get('acc', float('nan')):.4f} escape={res['escape']} train_s={train_s:.0f}", flush=True)
    if args.save_ckpt and not interrupted:
        model.save_pretrained(outdir, safe_serialization=True)
        tok.save_pretrained(outdir)
    monitor.export_records(os.path.join(outdir, "power_tsc.json"))
    if not interrupted:
        with open(os.path.join(outdir, "DONE"), "w") as f:
            f.write("ok\n")
        if old_run is not None:
            old_run.drop()
    print(f"[TSC] Finished. train energy {train_J:.1f} J, wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
