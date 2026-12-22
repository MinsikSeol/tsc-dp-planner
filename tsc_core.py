"""
tsc_core.py -- run-time pieces of TSC-DP: schedule parsing, irreversible freezing (decommitment), merge of frozen
adapters into the frozen weight, and a one-shot probe that shows where the backward graph starts.

Freezing is exact: the frozen adapters get no gradient.  Every layer still runs its forward pass.  Below the lowest
layer that still trains, no tensor requires grad, so autograd builds no graph there.  That is why the chain cost
falls.  Nothing is dropped at random, no gradient is approximated, and the step count does not change.

Merge mode (default): when an adapter is frozen, W <- W + s * (A B)^T is applied once in fp32 and the module goes back
to the plain base linear.  This is the same merge as merge_lora before evaluation, done earlier.  It removes the
frozen adapter's forward kernels (2 small GEMMs + dropout per linear).  The scale s is not read from an attribute.
It is fitted from one probe:
    s = <y_delta, z> / <z, z>,   with y_delta = mod(x) - mod.base(x) and z = x A B,
measured in eval mode.  So the code does not depend on how LoRALinear stores alpha/r.  The fit error and the output
difference after the merge are logged.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def parse_schedule(spec, n_layers, parse_layers, allow_reentry=False):
    """'0:spread10;650:28,31;800:31' -> [(0, [..]), (650, [28, 31]), (800, [31])].
    Default: every stage is a subset of the one before (decommitment is irreversible).
    allow_reentry=True: every stage is a subset of the FIRST stage (adapters exist only there), so a frozen adapter
    may train again later, e.g. '0:spread10;250:31;550:spread10;650:31'."""
    out = []
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        s, layers = part.split(":", 1)
        out.append((int(s), sorted(parse_layers(layers, n_layers))))
    if not out or out[0][0] != 0:
        raise ValueError("schedule must start at step 0")
    if not out[0][1]:
        raise ValueError("the first stage has no valid layer")
    first = set(out[0][1])
    for (s0, a), (s1, b) in zip(out, out[1:]):
        if s1 <= s0:
            raise ValueError("stage start steps must increase")
        if allow_reentry:
            if not set(b) <= first:
                raise ValueError(f"stage at step {s1}: {b} is not a subset of the first stage {sorted(first)} "
                                 f"(only adapters put on at step 0 can train again)")
        elif not set(b) <= set(a):
            raise ValueError(f"stage at step {s1}: {b} is not a subset of {a} (decommitment is irreversible)")
        if not b:
            raise ValueError("a stage must keep at least one adapter layer")
    return out


def reentries(schedule):
    """[(step, [layers trained again at that step])] for every stage that adds layers back."""
    out = []
    for (_, a), (s1, b) in zip(schedule, schedule[1:]):
        add = sorted(set(b) - set(a))
        if add:
            out.append((s1, add))
    return out


def _as_in_r(A, in_f):
    A = A.weight if isinstance(A, nn.Module) else A
    return A if A.shape[0] == in_f else A.t()


def _as_r_out(B, out_f):
    B = B.weight if isinstance(B, nn.Module) else B
    return B if B.shape[1] == out_f else B.t()


@torch.no_grad()
def merge_one(mod, n_probe=8):
    """Merge one LoRALinear (with .base, .lora_A, .lora_B) into its base weight.  Returns (base, info)."""
    base = mod.base
    W = base.weight
    in_f, out_f = W.shape[1], W.shape[0]
    A = _as_in_r(mod.lora_A, in_f).float()
    B = _as_r_out(mod.lora_B, out_f).float()
    was_training = mod.training
    mod.eval()
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(n_probe, in_f, generator=g).to(device=W.device, dtype=W.dtype)
    y_full = mod(x).float()
    y_base = base(x).float()
    z = x.float() @ A @ B
    zz = float((z * z).sum())
    s = float(((y_full - y_base) * z).sum()) / zz if zz > 0 else 0.0
    fit_err = float((y_full - y_base - s * z).abs().max()) if zz > 0 else 0.0
    W.copy_((W.float() + s * (A @ B).t()).to(W.dtype))
    y_new = base(x).float()
    diff = float((y_new - y_full).abs().max())
    ref = float(y_full.abs().max()) + 1e-12
    if was_training:
        mod.train()
    return base, {"scale": s, "fit_err": fit_err, "merge_max_abs": diff, "merge_rel": diff / ref}


def _lora_tensors(mod):
    return [p.weight if isinstance(p, nn.Module) else p for p in (mod.lora_A, mod.lora_B)]


class Committer:
    """Applies a parsed schedule to a LoraBank (tsc_lora.LoraBank).

    Freezing: requires_grad off, grad None; merge mode also merges the adapter into the frozen weight and puts the
    plain base linear back (its forward kernels disappear).
    Re-entry (a later stage lists a frozen layer again): the adapter trains again from the values it had when it was
    frozen.  Merge mode: just before such an adapter is merged, its base weight W0 is copied to CPU (exact bf16 copy,
    only for layers that a later stage trains again).  On re-entry W0 is copied back, so the base weight is again the
    pretrained one, and the LoRALinear goes back in place.  The LoRA tensors are also copied to CPU at the freeze and
    compared with torch.equal at re-entry (event key 'lora_unchanged').  Nothing else changes: the optimizer keeps
    its state for these tensors unless the caller clears it (last_thawed lists the tensors made trainable again).
    """

    def __init__(self, bank, schedule, mode="merge", log=print):
        if mode not in ("merge", "keep"):
            raise ValueError("mode must be merge or keep")
        self.bank, self.schedule, self.mode, self.log = bank, schedule, mode, log
        self.trained = set(schedule[0][1])
        self.events = []
        self.parked = {}            # id(mod) -> (layer, parent, child, mod, W0 on CPU or None, LoRA copies on CPU)
        self.last_thawed = []

    def stage_at(self, step):
        k = 0
        for i, (s, _) in enumerate(self.schedule):
            if step >= s:
                k = i
        return k

    def _later(self, step):
        """layers that a stage starting after `step` trains"""
        out = set()
        for s, layers in self.schedule:
            if s > step:
                out |= set(layers)
        return out

    def apply(self, step):
        """Call at the start of optimizer step `step`.  Returns True if a layer was frozen or trained again."""
        self.last_thawed = []
        for s, layers in self.schedule:
            if s == step and s > 0:
                return self._change(step, set(layers))
        return False

    @torch.no_grad()
    def _change(self, step, keep):
        drop = sorted(self.trained - keep)
        add = sorted(keep - self.trained)
        later = self._later(step)
        infos, n_saved = [], 0
        for li, br, parent, ch, mod in list(self.bank.rec):
            if li not in drop or getattr(parent, ch) is not mod:
                continue
            ps = _lora_tensors(mod)
            for p in ps:
                p.requires_grad_(False)
                p.grad = None
            W0 = None
            if self.mode == "merge":
                if li in later:              # this adapter trains again later: keep the exact base weight
                    W0 = mod.base.weight.detach().to("cpu", copy=True)
                    n_saved += 1
                base, info = merge_one(mod)
                setattr(parent, ch, base)
                infos.append(info)
            copies = [p.detach().to("cpu", copy=True) for p in ps] if li in later else None
            self.parked[id(mod)] = (li, parent, ch, mod, W0, copies)
        thawed, unchanged, n_rest = [], True, 0
        for key, (li, parent, ch, mod, W0, copies) in list(self.parked.items()):
            if li not in add:
                continue
            if copies is None:
                raise RuntimeError(f"layer {li} trains again at step {step} but was frozen without a copy")
            if self.mode == "merge":
                if getattr(parent, ch) is not mod.base or W0 is None:
                    raise RuntimeError(f"layer {li}: merged module not found or no saved base weight")
                mod.base.weight.copy_(W0.to(device=mod.base.weight.device))
                setattr(parent, ch, mod)
                n_rest += 1
            ps = _lora_tensors(mod)
            unchanged &= all(torch.equal(p.detach().cpu(), c) for p, c in zip(ps, copies))
            for p in ps:
                p.requires_grad_(True)
            thawed += ps
            del self.parked[key]
        self.trained = keep
        self.last_thawed = thawed
        ev = {"step": step, "frozen_layers": drop, "trained_layers": sorted(keep), "mode": self.mode}
        if infos:
            ev["merge_max_rel"] = max(i["merge_rel"] for i in infos)
            ev["fit_err_max"] = max(i["fit_err"] for i in infos)
            ev["n_merged"] = len(infos)
        if n_saved:
            ev["n_base_saved"] = n_saved
        if add:
            ev.update(thawed_layers=add, n_thawed_tensors=len(thawed), n_base_restored=n_rest, lora_unchanged=unchanged)
        self.events.append(ev)
        msg = f"[TSC] step {step}:"
        if drop:
            msg += f" decommit layers {drop} ({self.mode})"
            if infos:
                msg += f", merged {ev['n_merged']} linears, max rel diff {ev['merge_max_rel']:.2e}"
            if n_saved:
                msg += f", base weights kept on CPU for re-entry: {n_saved}"
            msg += ";"
        if add:
            msg += (f" RE-ENTRY layers {add}: {n_rest} base weights restored, {len(thawed)} LoRA tensors trainable "
                    f"again, LoRA unchanged while frozen: {unchanged};")
        self.log(msg + f" still training {sorted(keep)}")
        return bool(drop or add)


def reentry_optimizer(opt, tensors, how="keep"):
    """Re-entry: 'keep' leaves the optimizer state of the re-entering tensors as it is (training resumes as if it had
    paused); 'reset' clears it, so AdamW starts them again (step 0, zero moments).  Returns the last optimizer step
    count of the first tensor, or None if it has no state."""
    if how not in ("keep", "reset"):
        raise ValueError("how must be keep or reset")
    st0 = opt.state.get(tensors[0], {}) if tensors else {}
    prev = int(st0["step"]) if "step" in st0 else None
    if how == "reset":
        for p in tensors:
            opt.state.pop(p, None)
    return prev


class DepthProbe:
    """One forward: record which decoder layers produce an output that requires grad (= backward runs there)."""

    def __init__(self, layers):
        self.layers, self.hit, self.handles = layers, {}, []

    def __enter__(self):
        for i, layer in enumerate(self.layers):
            def hook(m, inp, out, i=i):
                h = out[0] if isinstance(out, (tuple, list)) else out
                self.hit[i] = bool(getattr(h, "requires_grad", False))
            self.handles.append(layer.register_forward_hook(hook))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles = []

    def depth(self):
        on = [i for i, v in sorted(self.hit.items()) if v]
        return (len(self.layers) - min(on)) if on else 0, on
