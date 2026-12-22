"""
tsc_lora.py -- LoRA layers for train_tsc.py: put adapters on every linear of a decoder, keep them only on chosen layers,
merge them back, and load a LLaMA-type model in bf16 with all this done.
"""

from __future__ import annotations

import math
import re

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Drop-in replacement for nn.Linear with low-rank adaptation."""

    def __init__(self, base_linear: nn.Linear, r: int, alpha: int, dropout: float = 0.05):
        super().__init__()
        self.base = base_linear
        self.base.requires_grad_(False)

        in_f, out_f = base_linear.in_features, base_linear.out_features
        # LoRA params in fp32 for training precision (cast in forward)
        self.lora_A = nn.Parameter(torch.empty(in_f, r, dtype=torch.float32,
                                               device=base_linear.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(r, out_f, dtype=torch.float32,
                                               device=base_linear.weight.device))
        # U(-1/sqrt(in_f), +1/sqrt(in_f)): the usual LoRA initialisation
        bound = 1.0 / math.sqrt(in_f)
        nn.init.uniform_(self.lora_A, -bound, bound)

        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        base_out = self.base(x)
        # Cast x to fp32 for LoRA computation, then back to base dtype
        x_f = x.float()
        lora_out = (self.dropout(x_f) @ self.lora_A @ self.lora_B * self.scaling).to(base_out.dtype)
        return base_out + lora_out

    def merge_and_get_linear(self) -> nn.Linear:
        """Merge LoRA into base weight and return a plain nn.Linear."""
        with torch.no_grad():
            self.base.weight.data += (self.lora_B.T @ self.lora_A.T) * self.scaling
        return self.base


_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def layer_index_of(name: str) -> int | None:
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def apply_lora(model: nn.Module, r: int, alpha: int, dropout: float,
               target_modules: str | list[str], l_min: int = 0) -> list[str]:
    """Replace target nn.Linear modules with LoRALinear. Returns list of replaced names.

    l_min > 0: decoder layers below l_min get no adapter."""
    replaced = []
    all_linear = (target_modules == "all-linear")

    named_modules = list(model.named_modules())
    for name, module in named_modules:
        if not isinstance(module, nn.Linear):
            continue
        # Skip lm_head and embedding layers
        if name.endswith("lm_head") or "embed" in name:
            continue
        if not all_linear and not any(t in name for t in target_modules):
            continue
        li = layer_index_of(name)
        if l_min > 0 and (li is None or li < l_min):
            continue

        parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
        parent = model.get_submodule(parent_name) if parent_name else model
        lora_layer = LoRALinear(module, r=r, alpha=alpha, dropout=dropout)
        setattr(parent, child_name, lora_layer)
        replaced.append(name)

    return replaced


def merge_lora(model: nn.Module):
    """Merge all LoRA layers back into base weights."""
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model.get_submodule(parent_name) if parent_name else model
            merged = module.merge_and_get_linear()
            setattr(parent, child_name, merged)


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    base = model.model if hasattr(model, "model") else model
    return base.layers


class LoraBank:
    """Every LoRALinear created by apply_lora(all-linear) is kept here; activate(E) puts the adapter in place
    on layers in E and the plain base linear elsewhere (reversible)."""

    def __init__(self, model: nn.Module, lora_cls):
        self.model, self.lora_cls = model, lora_cls
        self.rec = []                          # (layer idx, branch 'attn'|'mlp', parent, child, lora module)
        for li, layer in enumerate(decoder_layers(model)):
            for name, mod in list(layer.named_modules()):
                if isinstance(mod, lora_cls):
                    pn, ch = name.rsplit(".", 1) if "." in name else ("", name)
                    parent = layer.get_submodule(pn) if pn else layer
                    br = "attn" if name.startswith("self_attn") else "mlp"
                    self.rec.append((li, br, parent, ch, mod))
        self.E = sorted({r[0] for r in self.rec})
        self.targets = "all"

    def activate(self, E, targets: str = "all"):
        E = set(E)
        for li, br, parent, ch, mod in self.rec:
            on = li in E and (targets == "all" or targets == br)
            setattr(parent, ch, mod if on else mod.base)
        self.E, self.targets = sorted(E), targets

    def active(self):
        return [r for r in self.rec if getattr(r[2], r[3]) is r[4]]

    def params(self):
        out = []
        for r in self.active():
            out += [r[4].lora_A, r[4].lora_B]
        return out


def patch_bf16_triu_tril():
    """torch 2.0 on CUDA has no bfloat16 triu/tril, which the LLaMA causal mask needs: do these two in fp32."""
    if getattr(torch, "_tsc_bf16_triu_patch", False):
        return

    orig_triu = torch.triu
    orig_tril = torch.tril

    def safe_triu(input, diagonal=0, *, out=None):
        if input.is_cuda and input.dtype == torch.bfloat16:
            y = orig_triu(input.float(), diagonal=diagonal).to(dtype=input.dtype)
            if out is not None:
                out.copy_(y)
                return out
            return y
        return orig_triu(input, diagonal=diagonal, out=out)

    def safe_tril(input, diagonal=0, *, out=None):
        if input.is_cuda and input.dtype == torch.bfloat16:
            y = orig_tril(input.float(), diagonal=diagonal).to(dtype=input.dtype)
            if out is not None:
                out.copy_(y)
                return out
            return y
        return orig_tril(input, diagonal=diagonal, out=out)

    torch.triu = safe_triu
    torch.tril = safe_tril
    torch._tsc_bf16_triu_patch = True


def load_model(name, layers, r, alpha, dropout, targets, device):
    """-> (model, tokenizer, number of layers, bank).  Every linear gets an adapter first and the ones outside `layers`
    are then removed, so the random numbers used do not depend on the chosen layers."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    patch_bf16_triu_tril()
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, use_cache=False).to(device)
    model.requires_grad_(False)
    apply_lora(model, r=r, alpha=alpha, dropout=dropout, target_modules="all-linear", l_min=0)
    bank = LoraBank(model, LoRALinear)
    bank.activate(layers, targets)
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model.config.pad_token_id = tok.pad_token_id
    return model, tok, len(decoder_layers(model)), bank
