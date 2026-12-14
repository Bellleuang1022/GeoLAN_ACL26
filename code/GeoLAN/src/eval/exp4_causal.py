#!/usr/bin/env python3
"""
exp4_causal.py

GeoLAN Exp. 4: Causal (Patch/Ablation) Validation.
- Layerwise activation patching (clean -> corrupted) at final prompt token, measuring restoration of answer margin.
- Grain sufficiency/comprehensiveness via keep/remove projections onto Exp1 PCA components at a chosen layer.
"""
from __future__ import annotations

import argparse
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


def get_decoder_layers(model) -> List[torch.nn.Module]:
    # LLaMA, Qwen, Mistral: model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    # Gemma3ForConditionalGeneration: get_decoder().layers
    if hasattr(model, "get_decoder"):
        try:
            decoder = model.get_decoder()
            if hasattr(decoder, "layers"):
                return list(decoder.layers)
        except:
            pass
    # GPT2, etc: model.transformer.h
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    # Fallback checks
    for attr in ["layers", "h"]:
        if hasattr(model, attr):
            return list(getattr(model, attr))
    raise AttributeError("Cannot locate decoder layers for this model architecture.")


def mmlu_prompt(ex: Dict) -> Tuple[str, int]:
    q = ex["question"]
    choices = ex["choices"]
    letters = ["A", "B", "C", "D"]
    lines = [q]
    for L, c in zip(letters, choices):
        lines.append(f"{L}. {c}")
    lines.append("Answer:")
    return "\n".join(lines), int(ex["answer"])


def corrupt_prompt(prompt: str, mode: str) -> str:
    if mode == "template":
        return "Read carefully and answer the following multiple-choice question.\n\n" + prompt
    if mode == "noise":
        return "Note: ignore irrelevant details.\n\n" + prompt
    raise ValueError(mode)


@torch.no_grad()
def logprob_continuation(model, tok, prompt: str, cont: str, device: torch.device) -> float:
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
def mmlu_margin(model, tok, prompt: str, correct: int, device: torch.device) -> Tuple[float, int]:
    conts = [f" {L}" for L in ["A", "B", "C", "D"]]
    lps = [logprob_continuation(model, tok, prompt, c, device=device) for c in conts]
    pred = int(np.argmax(lps))
    corr_lp = lps[correct]
    best_wrong = max([lps[i] for i in range(4) if i != correct])
    return float(corr_lp - best_wrong), pred


@torch.no_grad()
def capture_layer_hiddens(model, tok, prompt: str, layers: List[int], device: torch.device) -> Tuple[Dict[int, torch.Tensor], int]:
    enc = tok(prompt, return_tensors="pt", truncation=True).to(device)
    attn = enc["attention_mask"]
    idx = int(attn.long().sum(dim=1).item() - 1)
    out = model(input_ids=enc["input_ids"], attention_mask=attn, output_hidden_states=True, use_cache=False, return_dict=True)
    hs = out.hidden_states
    return {l: hs[l + 1][0, idx, :].detach() for l in layers}, idx


def project_keep(v: torch.Tensor, comps: torch.Tensor, k: int) -> torch.Tensor:
    C = comps[:k]
    return (v @ C.T) @ C


def project_remove(v: torch.Tensor, comps: torch.Tensor, k: int) -> torch.Tensor:
    return v - project_keep(v, comps, k=k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name_or_path", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--mmlu_dataset", type=str, default="cais/mmlu")
    ap.add_argument("--mmlu_split", type=str, default="test")
    ap.add_argument("--max_examples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--layers", type=str, default="0,4,8,12,16,20,24,28,31")
    ap.add_argument("--corruption", type=str, default="template", choices=["template", "noise"])

    ap.add_argument("--decomp_dir", type=str, default=None)
    ap.add_argument("--grain_layer", type=int, default=31)
    ap.add_argument("--grain_method", type=str, default="pca", choices=["pca", "ica", "dict"])
    ap.add_argument("--k_list", type=str, default="4,8,16,32,64,128")

    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    args = ap.parse_args()

    seed_all(args.seed)
    ensure_dir(args.out_dir)

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    k_list = [int(x) for x in args.k_list.split(",") if x.strip()]
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    tok = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path, torch_dtype=dtype, low_cpu_mem_usage=True, device_map=None
    ).to(device)
    model.eval()

    # Ensure requested layers and grain_layer are valid for this model depth to avoid
    # IndexError when indexing hidden_states.
    num_layers = getattr(model.config, "num_hidden_layers", None)
    if num_layers is None:
        try:
            num_layers = len(model.model.layers)  # type: ignore[attr-defined]
        except Exception:
            num_layers = None

    if num_layers is not None:
        original_layers = layers[:]
        layers = [l for l in layers if 0 <= l < num_layers]
        dropped = sorted(set(original_layers) - set(layers))
        if dropped:
            print(f"[warning] Dropping invalid layers {dropped} for model with {num_layers} layers.")

        if not (0 <= args.grain_layer < num_layers):
            print(f"[warning] grain_layer {args.grain_layer} invalid for depth {num_layers}; resetting to last layer {num_layers-1}.")
            args.grain_layer = num_layers - 1

        if not layers:
            k = min(5, num_layers)
            step = max(1, num_layers // k)
            layers = list(range(0, num_layers, step))[:k]
            print(f"[warning] No valid layers requested; using evenly spaced layers {layers} for depth {num_layers}.")

    if not layers:
        raise ValueError("No valid layers available for causal faithfulness analysis.")

    rng = random.Random(args.seed)
    items = []
    try:
        cfgs = get_dataset_config_names(args.mmlu_dataset)
    except Exception:
        cfgs = []
    if cfgs:
        rng.shuffle(cfgs)
        for cfg in cfgs:
            ds = load_dataset(args.mmlu_dataset, cfg, split=args.mmlu_split)
            idxs = list(range(len(ds)))
            rng.shuffle(idxs)
            for i in idxs[: min(50, len(idxs))]:
                ex = dict(ds[int(i)])
                ex["subject"] = cfg
                items.append(ex)
            if len(items) >= args.max_examples:
                break
    else:
        ds = load_dataset(args.mmlu_dataset, split=args.mmlu_split)
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for i in idxs[: args.max_examples]:
            items.append(dict(ds[int(i)]))
    items = items[: args.max_examples]

    comps = None
    mean = None
    if args.decomp_dir:
        comp_path = os.path.join(args.decomp_dir, f"layer{args.grain_layer}_{args.grain_method}_components.npy")
        mean_path = os.path.join(args.decomp_dir, f"layer{args.grain_layer}_mean.npy")
        if os.path.exists(comp_path) and os.path.exists(mean_path):
            comps = torch.from_numpy(np.load(comp_path)).to(device=device, dtype=torch.float32)
            mean = torch.from_numpy(np.load(mean_path)).to(device=device, dtype=torch.float32)
            if args.grain_method != "pca":
                print("[warn] Grain interventions assume orthonormal components (PCA). ICA/DICT will be approximate.")
        else:
            print("[warn] decomp artifacts missing; disabling grain interventions.")
            comps, mean = None, None

    dec_layers = get_decoder_layers(model)

    patch_restores = {str(l): [] for l in layers}
    base_stats = {"clean_margin": [], "corr_margin": [], "clean_acc": [], "corr_acc": []}

    for ex_i, ex in enumerate(items):
        clean_prompt, ans = mmlu_prompt(ex)
        corr_prompt = corrupt_prompt(clean_prompt, mode=args.corruption)

        clean_margin, clean_pred = mmlu_margin(model, tok, clean_prompt, ans, device=device)
        corr_margin, corr_pred = mmlu_margin(model, tok, corr_prompt, ans, device=device)

        base_stats["clean_margin"].append(clean_margin)
        base_stats["corr_margin"].append(corr_margin)
        base_stats["clean_acc"].append(1.0 if clean_pred == ans else 0.0)
        base_stats["corr_acc"].append(1.0 if corr_pred == ans else 0.0)

        clean_h, pos = capture_layer_hiddens(model, tok, clean_prompt, layers=layers, device=device)

        for l in layers:
            layer_mod = dec_layers[l]

            def _hook(module, inp, out):
                if isinstance(out, tuple):
                    h, rest = out[0], out[1:]
                else:
                    h, rest = out, None
                h2 = h.clone()
                h2[0, pos, :] = clean_h[l].to(h2.dtype)
                return h2 if rest is None else (h2,) + rest

            handle = layer_mod.register_forward_hook(_hook)
            try:
                patched_margin, _ = mmlu_margin(model, tok, corr_prompt, ans, device=device)
            finally:
                handle.remove()

            denom = (clean_margin - corr_margin)
            restore = 0.0 if abs(denom) < 1e-8 else (patched_margin - corr_margin) / denom
            patch_restores[str(l)].append(float(restore))

        if (ex_i + 1) % 50 == 0:
            print(f"[{ex_i+1}/{len(items)}] clean_acc={np.mean(base_stats['clean_acc']):.3f} corr_acc={np.mean(base_stats['corr_acc']):.3f}")

    causal_summary = {
        "n": int(len(items)),
        "base": {
            "clean_margin_mean": float(np.mean(base_stats["clean_margin"])),
            "corr_margin_mean": float(np.mean(base_stats["corr_margin"])),
            "clean_acc": float(np.mean(base_stats["clean_acc"])),
            "corr_acc": float(np.mean(base_stats["corr_acc"])),
        },
        "restore_by_layer_mean": {l: float(np.mean(v)) for l, v in patch_restores.items()},
        "restore_by_layer_std": {l: float(np.std(v)) for l, v in patch_restores.items()},
    }

    grain_summary = None
    if comps is not None and mean is not None:
        keep_results = {str(k): [] for k in k_list}
        rem_results = {str(k): [] for k in k_list}

        layer_mod = dec_layers[args.grain_layer]

        for ex in items:
            prompt, ans = mmlu_prompt(ex)
            _, pos = capture_layer_hiddens(model, tok, prompt, layers=[args.grain_layer], device=device)

            for k in k_list:
                def _hook_keep(module, inp, out):
                    if isinstance(out, tuple):
                        h, rest = out[0], out[1:]
                    else:
                        h, rest = out, None
                    h2 = h.clone().to(torch.float32)
                    v = h2[0, pos, :] - mean
                    h2[0, pos, :] = (project_keep(v, comps, k=k) + mean)
                    h2 = h2.to(h.dtype)
                    return h2 if rest is None else (h2,) + rest

                handle = layer_mod.register_forward_hook(_hook_keep)
                try:
                    m_keep, _ = mmlu_margin(model, tok, prompt, ans, device=device)
                finally:
                    handle.remove()
                keep_results[str(k)].append(float(m_keep))

                def _hook_rem(module, inp, out):
                    if isinstance(out, tuple):
                        h, rest = out[0], out[1:]
                    else:
                        h, rest = out, None
                    h2 = h.clone().to(torch.float32)
                    v = h2[0, pos, :] - mean
                    h2[0, pos, :] = (project_remove(v, comps, k=k) + mean)
                    h2 = h2.to(h.dtype)
                    return h2 if rest is None else (h2,) + rest

                handle = layer_mod.register_forward_hook(_hook_rem)
                try:
                    m_rem, _ = mmlu_margin(model, tok, prompt, ans, device=device)
                finally:
                    handle.remove()
                rem_results[str(k)].append(float(m_rem))

        grain_summary = {
            "grain_layer": int(args.grain_layer),
            "grain_method": args.grain_method,
            "keep_only_margin_mean": {k: float(np.mean(v)) for k, v in keep_results.items()},
            "remove_only_margin_mean": {k: float(np.mean(v)) for k, v in rem_results.items()},
        }

    out = {"config": vars(args), "causal_tracing": causal_summary, "grain_interventions": grain_summary}
    json_dump(out, os.path.join(args.out_dir, "exp4_causal_results.json"))
    print(f"[done] wrote {os.path.join(args.out_dir, 'exp4_causal_results.json')}")


if __name__ == "__main__":
    main()
