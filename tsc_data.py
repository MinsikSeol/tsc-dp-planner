"""
tsc_data.py -- CommonsenseQA for train_tsc.py: training sequences, evaluation prompts, answer rule.
The data set itself is not part of this repository; the `datasets` package downloads it.
"""

from __future__ import annotations

import random

from datasets import load_dataset
from torch.utils.data import DataLoader

LETTERS = ("A", "B", "C", "D", "E")


def build_data_loader(tokenizer, max_len: int, batch_size: int):
    """CSQA training set, one fixed-length sequence per question; only the answer letter has a label."""
    data = load_dataset("commonsense_qa", split="train")
    data = data.filter(lambda x: len(x["question"].strip()) > 0)

    def tokenize_csqa(ex):
        q = (ex.get("question") or "").strip()
        choices = ex.get("choices") or {}
        labels_list = choices.get("label") or []
        texts = choices.get("text") or []
        choice_str = " ".join(f"({l}) {t}" for l, t in zip(labels_list, texts))
        ans_key = (ex.get("answerKey") or "").strip()
        prompt = f"Question: {q}\nChoices: {choice_str}\nAnswer:"
        full = prompt + f" {ans_key}"

        full_ids = tokenizer(full, add_special_tokens=False).input_ids
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        p = len(prompt_ids)

        bos_id = tokenizer.bos_token_id
        if bos_id is not None:
            full_ids = [bos_id] + full_ids
            p += 1

        labels_seq = [-100] * p + full_ids[p:]
        full_ids = full_ids[:max_len]
        labels_seq = labels_seq[:max_len]
        attn = [1] * len(full_ids)

        pad_len = max_len - len(full_ids)
        if pad_len > 0:
            full_ids += [tokenizer.pad_token_id] * pad_len
            labels_seq += [-100] * pad_len
            attn += [0] * pad_len

        return {"input_ids": full_ids, "attention_mask": attn, "labels": labels_seq}

    data = data.map(tokenize_csqa)
    data = data.filter(lambda x: any(l != -100 for l in x["labels"]))
    data.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    return DataLoader(data, batch_size=batch_size, shuffle=True, num_workers=0)


def build_examples(tok, split, max_len=256, n=0, data_seed=0, dataset=None):
    """Evaluation prompts, same text as in training.  n>0: random subset (data_seed, independent of the training seed)."""
    data = dataset if dataset is not None else load_dataset("commonsense_qa", split=split)
    data = data.filter(lambda x: len((x.get("question") or "").strip()) > 0)
    rows = list(range(len(data)))
    if n and n < len(rows):
        rng = random.Random(data_seed)
        rng.shuffle(rows)
        rows = sorted(rows[:n])
    out = []
    for i in rows:
        e = data[i]
        ch = e["choices"]
        if (e.get("answerKey") or "").strip() not in LETTERS:
            continue
        choice_str = " ".join(f"({l}) {t}" for l, t in zip(ch["label"], ch["text"]))
        prompt = f"Question: {e['question'].strip()}\nChoices: {choice_str}\nAnswer:"
        ids = tok(prompt, add_special_tokens=False).input_ids
        if tok.bos_token_id is not None:
            ids = [tok.bos_token_id] + ids
        out.append({"ids": ids[-max_len:], "y": LETTERS.index(e["answerKey"].strip()), "labels": list(ch["label"])})
    return out


def letter_ids(tok):
    """first token of ' A'..' E' and of 'A'..'E'"""
    sp_first = [tok(f" {l}", add_special_tokens=False).input_ids[0] for l in LETTERS]
    bare = [tok(l, add_special_tokens=False).input_ids[0] for l in LETTERS]
    return sp_first + bare


def pick_answer(lg10, labels):
    """index of the offered letter with the highest logit, with or without a leading space"""
    best, bl = None, float("-inf")
    for j, l in enumerate(LETTERS):
        if l not in labels:
            continue
        for v in (float(lg10[j]), float(lg10[5 + j])):
            if v > bl:
                bl, best = v, j
    return best
