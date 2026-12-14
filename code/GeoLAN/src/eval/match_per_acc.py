#!/usr/bin/env python3
"""
match_per_acc.py

Given two run directories with multiple checkpoints, evaluate MMLU accuracy on a fixed subset
and select checkpoint pairs that match (min abs diff).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import get_dataset_config_names, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def json_dump(obj, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def mmlu_prompt(ex: Dict) -> Tuple[str, int]:
    q = ex["question"]
    choices = ex["choices"]
    letters = ["A", "B", "C", "D"]
    lines = [q]
    for L, c in zip(letters, choices):
        lines.append(f"{L}. {c}")
    lines.append("Answer:")
    return "\n".join(lines), int(ex["answer"])


@torch.no_grad()
def logprob_cont(model, tok, prompt: str, cont: str, device: torch.device) -> float:
    enc_p = tok(prompt, return_tensors="pt", truncation=True).to(device)
    enc_c = tok(cont, return_tensors="pt", add_special_tokens=False).to(device)
    input_ids = torch.cat([enc_p["input_ids"], enc_c["input_ids"]], dim=1)
    attn = torch.ones_like(input_ids)
    out = model(input_ids=input_ids, attention_mask=attn, use_cache=False, return_dict=True)
    logits = out.logits.to(torch.float32)
    cont_ids = enc_c["input_ids"][0]
    start = enc_p["input_ids"].shape[1] - 1
    lp = 0.0
    for i, tid in enumerate(cont_ids):
        pos = start + i
        lp += float(torch.log_softmax(logits[0, pos, :], dim=-1)[int(tid)].item())
    return float(lp)


@torch.no_grad()
def mmlu_acc(model, tok, items: List[Dict], device: torch.device) -> float:
    correct = 0
    for ex in items:
        prompt, ans = mmlu_prompt(ex)
        lps = [logprob_cont(model, tok, prompt, f" {L}", device=device) for L in ["A", "B", "C", "D"]]
        pred = int(np.argmax(lps))
        correct += int(pred == ans)
    return float(correct / max(1, len(items)))


def load_mmlu_subset(dataset_name: str, split: str, n: int, seed: int) -> List[Dict]:
    rng = random.Random(seed)
    out = []
    try:
        cfgs = get_dataset_config_names(dataset_name)
    except Exception:
        cfgs = []
    if cfgs:
        rng.shuffle(cfgs)
        per = max(1, n // max(1, len(cfgs)))
        for cfg in cfgs:
            ds = load_dataset(dataset_name, cfg, split=split)
            idxs = list(range(len(ds)))
            rng.shuffle(idxs)
            for i in idxs[: min(per, len(idxs))]:
                out.append(dict(ds[int(i)]))
            if len(out) >= n:
                break
    else:
        ds = load_dataset(dataset_name, split=split)
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for i in idxs[:n]:
            out.append(dict(ds[int(i)]))
    rng.shuffle(out)
    return out[:n]


def list_checkpoints(run_dir: str, pattern: str = "checkpoint-*") -> List[str]:
    paths = sorted(glob.glob(os.path.join(run_dir, pattern)))
    if os.path.exists(os.path.join(run_dir, "final")):
        paths.append(os.path.join(run_dir, "final"))
    return paths


def load_model(path: str, dtype: torch.dtype, device: torch.device):
    tok = AutoTokenizer.from_pretrained(path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, low_cpu_mem_usage=True, device_map=None).to(device)
    model.eval()
    return model, tok


def maybe_downsample(paths: List[str], max_ckpts: int, seed: int) -> List[str]:
    if len(paths) <= max_ckpts:
        return paths
    rng = random.Random(seed)
    keep = {paths[0], paths[-1]}
    if max_ckpts > 2:
        mids = paths[1:-1]
        step = max(1, len(mids) // (max_ckpts - 2))
        for i in range(0, len(mids), step):
            keep.add(mids[i])
    out = [p for p in paths if p in keep]
    if len(out) > max_ckpts:
        rng.shuffle(out)
        out = out[:max_ckpts]
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=None, help="YAML/JSON config path")
    ap.add_argument("--baseline_run_dir", type=str, default=None)
    ap.add_argument("--geolan_run_dir", type=str, default=None)
    ap.add_argument("--checkpoint_glob", type=str, default="checkpoint-*")
    ap.add_argument("--max_checkpoints", type=int, default=8)

    ap.add_argument("--mmlu_dataset", type=str, default="cais/mmlu")
    ap.add_argument("--mmlu_split", type=str, default="test")
    ap.add_argument("--n_eval", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()

    cfg = {}
    if args.config:
        if args.config.endswith(".json"):
            with open(args.config, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        else:
            try:
                import yaml  # type: ignore
                with open(args.config, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
            except Exception:
                raise RuntimeError("YAML config requires PyYAML. Install pyyaml or pass a .json config.")

    baseline_dir = args.baseline_run_dir or cfg.get("baseline_run_dir")
    geolan_dir = args.geolan_run_dir or cfg.get("geolan_run_dir")
    if not baseline_dir or not geolan_dir:
        raise ValueError("Provide baseline/geolan run dirs via args or config.")

    seed_all(args.seed)
    ensure_dir(args.out_dir)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    eval_items = load_mmlu_subset(args.mmlu_dataset, args.mmlu_split, n=args.n_eval, seed=args.seed)
    json_dump({"n_eval": len(eval_items), "seed": args.seed}, os.path.join(args.out_dir, "eval_subset_meta.json"))

    base_ckpts = maybe_downsample(list_checkpoints(baseline_dir, args.checkpoint_glob), args.max_checkpoints, args.seed)
    geo_ckpts = maybe_downsample(list_checkpoints(geolan_dir, args.checkpoint_glob), args.max_checkpoints, args.seed)

    def eval_ckpts(paths: List[str], tag: str) -> Dict[str, float]:
        out = {}
        for p in paths:
            print(f"[eval:{tag}] {p}")
            model, tok = load_model(p, dtype=dtype, device=device)
            acc = mmlu_acc(model, tok, eval_items, device=device)
            out[p] = float(acc)
            del model
            torch.cuda.empty_cache()
        return out

    base_acc = eval_ckpts(base_ckpts, "baseline")
    geo_acc = eval_ckpts(geo_ckpts, "geolan")

    matches = []
    for g_path, g_acc in geo_acc.items():
        b_path, b_acc = min(base_acc.items(), key=lambda kv: abs(kv[1] - g_acc))
        matches.append({
            "geolan_ckpt": g_path, "geolan_acc": g_acc,
            "baseline_ckpt": b_path, "baseline_acc": b_acc,
            "abs_diff": float(abs(b_acc - g_acc)),
        })
    matches = sorted(matches, key=lambda x: x["abs_diff"])

    out = {"config": vars(args), "baseline_acc": base_acc, "geolan_acc": geo_acc, "matches_sorted": matches, "best_match": matches[0] if matches else None}
    json_dump(out, os.path.join(args.out_dir, "match_per_acc_results.json"))
    print(f"[done] wrote {os.path.join(args.out_dir, 'match_per_acc_results.json')}")


if __name__ == "__main__":
    main()
