"""
test_train.py -- checks of the training side on a tiny random LLaMA.  CPU only: no GPU, no download.
Needs torch, transformers, datasets (NVML is replaced by a stand-in).
  [1] LoRA on every linear: output unchanged at the start; adapters only on the chosen layers get gradients
  [2] freezing with merge: same model output, backward depth as planned, frozen adapters get no gradient
  [3] a run with merge = the same run with the frozen adapters left in place
  [4] CSQA sequences: only the answer letter has a label, padding is masked; the answer rule
  [5] energy: trapezoidal integral of a known power curve, over a whole window and a part of it
  [6] train_tsc.py refuses wrong arguments before it touches an older result
Run: python test_train.py   (exit code 0 = all pass)
"""
import copy
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
nv = types.ModuleType("pynvml")                       # stand-in: only what PowerMonitor calls
nv.nvmlInit = nv.nvmlShutdown = lambda: None
nv.nvmlDeviceGetHandleByIndex = nv.nvmlDeviceGetHandleByUUID = lambda i: i
nv.nvmlDeviceGetPowerUsage = lambda h: 100000
nv.nvmlDeviceGetUtilizationRates = lambda h: types.SimpleNamespace(gpu=50)
sys.modules["pynvml"] = nv

import torch  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

import tsc_data  # noqa: E402
from tsc_core import Committer, DepthProbe  # noqa: E402
from tsc_lora import LoRALinear, LoraBank, apply_lora, decoder_layers, merge_lora  # noqa: E402
from tsc_power import PowerMonitor  # noqa: E402

bad = []


def check(name, ok, note=""):
    print(f"[test_train] {name}: {'PASS' if ok else 'FAIL'} {note}")
    if not ok:
        bad.append(name)


def tiny():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=6, num_attention_heads=4,
                      num_key_value_heads=4, max_position_embeddings=64, use_cache=False)
    return LlamaForCausalLM(cfg).requires_grad_(False)


def with_lora(layers, dropout=0.0):
    m = tiny()
    torch.manual_seed(1)
    apply_lora(m, r=4, alpha=8, dropout=dropout, target_modules="all-linear")
    bank = LoraBank(m, LoRALinear)
    bank.activate(layers)
    return m, bank


def train(mode, sched, steps=9):
    m, bank = with_lora(sched[0][1])
    com = Committer(bank, sched, mode=mode, log=lambda *_: None)
    params = bank.params()
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)
    g = torch.Generator().manual_seed(3)
    depth, losses = [], []
    for step in range(steps):
        com.apply(step)
        opt.zero_grad(set_to_none=True)
        x = torch.randint(0, 64, (2, 12), generator=g)
        with DepthProbe(decoder_layers(m)) as pr:
            loss = m(input_ids=x, labels=x).loss
        depth.append(pr.depth()[0])
        loss.backward()
        opt.step()
        losses.append(loss.item())
    grads = {li: all(p.grad is None for p in (mod.lora_A, mod.lora_B)) for li, _, _, _, mod in bank.rec}
    merge_lora(m)
    return m, depth, losses, grads


class Tok:
    bos_token_id, pad_token_id = 1, 0

    def __call__(self, s, add_special_tokens=False):
        return types.SimpleNamespace(input_ids=[2 + ord(c) % 60 for c in s])


def main():
    x = torch.randint(0, 64, (2, 12), generator=torch.Generator().manual_seed(5))
    ref = tiny()(input_ids=x).logits
    m, bank = with_lora([1, 3, 5])
    same = torch.equal(m(input_ids=x).logits, ref)
    m(input_ids=x, labels=x).loss.backward()
    got = sorted({li for li, _, _, _, mod in bank.rec if mod.lora_B.grad is not None})
    check("[1] LoRA start and placement", same and got == [1, 3, 5] and len(bank.params()) == 2 * 7 * 3, str(got))

    m, bank = with_lora([1, 3, 5])
    for p in bank.params():
        p.data.add_(0.05 * torch.randn_like(p))
    before = m(input_ids=x).logits
    Committer(bank, [(0, [1, 3, 5]), (2, [5])], log=lambda *_: None).apply(2)
    check("[2] output after freezing + merge", torch.allclose(before, m(input_ids=x).logits, atol=1e-5))
    sched = [(0, [1, 3, 5]), (3, [3, 5]), (6, [5])]
    a, depth, la, frozen = train("merge", sched)
    check("[2] backward depth 5 -> 3 -> 1, frozen adapters without gradient",
          depth == [5] * 3 + [3] * 3 + [1] * 3 and frozen[1] and frozen[3] and not frozen[5], str(depth))
    b, _, lb, _ = train("keep", sched)
    diff = max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))
    check("[3] merge run = keep run", diff < 1e-5 and max(abs(p - q) for p, q in zip(la, lb)) < 1e-5, f"(max diff {diff:.1e})")

    from datasets import Dataset
    rows = [{"question": f"q{i}?", "choices": {"label": list("ABCDE"), "text": ["a", "b", "c", "d", "e"]},
             "answerKey": "ABCDE"[i % 5]} for i in range(6)]
    tsc_data.load_dataset = lambda *a, **k: Dataset.from_list(copy.deepcopy(rows))
    it = next(iter(tsc_data.build_data_loader(Tok(), 128, 1)))
    lab, att = it["labels"][0], it["attention_mask"][0]
    n = int(att.sum())
    check("[4] training sequence", it["input_ids"].shape == (1, 128) and int((lab != -100).sum()) == 2
          and torch.equal(lab[n - 2:n], it["input_ids"][0, n - 2:n]) and bool((lab[n:] == -100).all()))
    ex = tsc_data.build_examples(Tok(), "validation")
    check("[4] evaluation prompts and answer rule", [e["y"] for e in ex] == [0, 1, 2, 3, 4, 0]
          and tsc_data.pick_answer([0, 1, 9, 0, 0, 0, 0, 0, 0, 0], list("ABDE")) == 1
          and tsc_data.pick_answer([0, 1, 0, 0, 0, 0, 0, 0, 7, 0], list("ABCDE")) == 3)

    mon = PowerMonitor(verbose=False)
    mon._active_samples = [(t / 10, 100.0 + 10 * t, 50.0) for t in range(11)]      # 100 W -> 200 W in 1 s
    e = [mon._integrate_samples(0.0, 1.0), mon._integrate_samples(0.25, 0.75), mon._integrate_samples(0.0, 0.05)]
    check("[5] energy integral", all(abs(p - q) < 1e-6 for p, q in zip(e, [150.0, 75.0, 5.125])), str([round(v, 3) for v in e]))

    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "runs", "r")
        os.makedirs(out)
        keep = os.path.join(out, "tsc_result.json")
        open(keep, "w").write("old")
        ok = True
        for x_ in (["--lr", "-1"], ["--lora_r", "0"], ["--max_steps", "0"], ["--lora_dropout", "1"], ["--seg", "-5"]):
            r = subprocess.run([sys.executable, os.path.join(HERE, "train_tsc.py"), "--schedule", "0:31", "--outdir", out,
                                "--clean", *x_], capture_output=True, text=True)
            ok &= r.returncode == 2 and open(keep).read() == "old"
        check("[6] wrong arguments leave an older result alone", ok)
    print("[test_train] " + ("all checks passed" if not bad else f"FAILED: {bad}"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
