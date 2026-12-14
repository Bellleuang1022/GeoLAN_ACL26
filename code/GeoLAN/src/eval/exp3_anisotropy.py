#!/usr/bin/env python3
"""
exp3_anisotropy.py

GeoLAN Exp. 3: Anisotropy Reduction and "Starburst" Geometry.
- Sample token embeddings across layers and token types (random vs final vs mean pool).
- Compute IsoScore layerwise + confidence intervals.
- Compute cone concentration = variance fraction explained by top eigenvalues.
- Optional Isomap projection for visualization.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import math
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import get_dataset_config_names, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from sklearn.manifold import Isomap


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


def mmlu_prompt(ex: Dict) -> str:
    q = ex["question"]
    choices = ex["choices"]
    letters = ["A", "B", "C", "D"]
    lines = [q]
    for L, c in zip(letters, choices):
        lines.append(f"{L}. {c}")
    lines.append("Answer:")
    return "\n".join(lines)


def load_mmlu_prompts(dataset_name: str, split: str, max_samples: int, seed: int) -> List[str]:
    rng = random.Random(seed)
    prompts: List[str] = []
    try:
        cfgs = get_dataset_config_names(dataset_name)
    except Exception:
        cfgs = []
    if cfgs:
        rng.shuffle(cfgs)
        per_cfg = max(1, max_samples // max(1, len(cfgs)))
        for cfg in cfgs:
            try:
                ds = load_dataset(dataset_name, cfg, split=split)
            except Exception:
                continue
            idxs = list(range(len(ds)))
            rng.shuffle(idxs)
            for i in idxs[: min(per_cfg, len(idxs))]:
                prompts.append(mmlu_prompt(ds[int(i)]))
            if len(prompts) >= max_samples:
                break
    else:
        ds = load_dataset(dataset_name, split=split)
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for i in idxs[:max_samples]:
            prompts.append(mmlu_prompt(ds[int(i)]))
    rng.shuffle(prompts)
    return prompts[:max_samples]


def isoscore(X: np.ndarray) -> float:
    """
    IsoScore (Rudman et al.): compute phi(X) from covariance eigenvalues, then normalize to [0,1].
    """
    m, n = X.shape
    if m < 2:
        return 0.0
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    eig = (s ** 2) / max(1, (m - 1))
    if eig.shape[0] < n:
        eig = np.pad(eig, (0, n - eig.shape[0]))
    eig = eig[:n].astype(np.float64)
    if np.allclose(eig, 0):
        return 0.0

    Sigma_hat = (math.sqrt(n) * eig) / (np.linalg.norm(eig) + 1e-12)
    ones = np.ones_like(Sigma_hat)
    denom = math.sqrt(2.0 * (n - math.sqrt(n))) + 1e-12
    delta = float(np.linalg.norm(Sigma_hat - ones) / denom)
    phi = ((n - (delta ** 2) * (n - math.sqrt(n))) ** 2) / (n ** 2)
    iso = (phi - (1.0 / n)) / (1.0 - (1.0 / n) + 1e-12)
    return float(max(0.0, min(1.0, iso)))


def cone_concentration(X: np.ndarray, topk: int = 10) -> float:
    m, n = X.shape
    if m < 2:
        return 0.0
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    eig = (s ** 2) / max(1, (m - 1))
    if eig.shape[0] < n:
        eig = np.pad(eig, (0, n - eig.shape[0]))
    eig = np.sort(eig)[::-1]
    tot = float(eig.sum() + 1e-12)
    return float(eig[:topk].sum() / tot)


@torch.no_grad()
def sample_embeddings(
    model,
    tok,
    prompts: List[str],
    layers: List[int],
    token_type: str,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> Dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = {l: [] for l in layers}
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True)
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        hs = model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
        B, T = input_ids.shape

        if token_type == "final":
            pos = (attn.long().sum(dim=1) - 1).clamp(min=0).cpu().numpy()
        elif token_type == "random":
            lens = attn.long().sum(dim=1).cpu().numpy()
            pos = np.array([int(rng.integers(0, max(1, L))) for L in lens], dtype=np.int64)
        elif token_type == "mean":
            pos = None
        else:
            raise ValueError(token_type)

        for l in layers:
            h = hs[l + 1].to(torch.float32)  # [B,T,D]
            if token_type == "mean":
                mask = attn.unsqueeze(-1).to(torch.float32)
                vec = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            else:
                idx = torch.tensor(pos, device=h.device, dtype=torch.long)
                vec = h[torch.arange(B, device=h.device), idx]
            out[l].append(vec.cpu().numpy())

    return {l: np.concatenate(v, axis=0) for l, v in out.items()}


def bootstrap_ci(vals: np.ndarray, seed: int, n_boot: int = 2000, alpha: float = 0.05) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = vals.shape[0]
    if n == 0:
        return (float("nan"), float("nan"))
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots.append(float(np.mean(vals[idx])))
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name_or_path", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--mmlu_dataset", type=str, default="cais/mmlu")
    ap.add_argument("--mmlu_split", type=str, default="test")
    ap.add_argument("--max_samples", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--layers", type=str, default="0,8,16,24,31")
    ap.add_argument("--token_types", type=str, default="random,final")
    ap.add_argument("--batch_size", type=int, default=4)

    ap.add_argument("--isomap", action="store_true")
    ap.add_argument("--isomap_n", type=int, default=2000)
    ap.add_argument("--isomap_dims", type=int, default=3)
    ap.add_argument("--isomap_neighbors", type=int, default=25)

    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    args = ap.parse_args()

    seed_all(args.seed)
    ensure_dir(args.out_dir)

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    token_types = [t.strip() for t in args.token_types.split(",") if t.strip()]
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    tok = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path, torch_dtype=dtype, low_cpu_mem_usage=True, device_map=None
    ).to(device)
    model.eval()

    # Ensure requested layers exist for this model depth to avoid IndexError when
    # indexing hidden_states. Drop invalid layers, and if none remain, select
    # up to 5 evenly spaced valid layers.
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

        if not layers:
            k = min(5, num_layers)
            step = max(1, num_layers // k)
            layers = list(range(0, num_layers, step))[:k]
            print(f"[warning] No valid layers requested; using evenly spaced layers {layers} for depth {num_layers}.")

    if not layers:
        raise ValueError("No valid layers available for anisotropy analysis.")

    prompts = load_mmlu_prompts(args.mmlu_dataset, args.mmlu_split, args.max_samples, args.seed)

    results = {"config": vars(args), "layers": layers, "token_types": token_types, "metrics": {}}
    emb_dir = os.path.join(args.out_dir, "embeddings")
    ensure_dir(emb_dir)

    for tt in token_types:
        E = sample_embeddings(model, tok, prompts, layers, tt, args.batch_size, device, args.seed + (hash(tt) % 10000))
        for l, mat in E.items():
            np.save(os.path.join(emb_dir, f"{tt}_layer{l}.npy"), mat.astype(np.float32))

        for l, mat in E.items():
            iso_vals = []
            rng = np.random.default_rng(args.seed + l)
            for _ in range(50):
                idx = rng.integers(0, mat.shape[0], size=min(mat.shape[0], 1024))
                iso_vals.append(isoscore(mat[idx]))
            iso_vals = np.array(iso_vals, dtype=np.float64)
            iso_mean = float(np.mean(iso_vals))
            iso_ci = bootstrap_ci(iso_vals, seed=args.seed + l, n_boot=2000)

            cone10 = float(cone_concentration(mat, topk=10))
            cone50 = float(cone_concentration(mat, topk=50))

            results["metrics"].setdefault(tt, {})[str(l)] = {
                "isoscore_mean": iso_mean,
                "isoscore_ci95": [float(iso_ci[0]), float(iso_ci[1])],
                "cone_concentration_top10": cone10,
                "cone_concentration_top50": cone50,
                "n_points": int(mat.shape[0]),
                "dim": int(mat.shape[1]),
            }

        if args.isomap:
            n = min(args.isomap_n, next(iter(E.values())).shape[0])
            sel = np.random.default_rng(args.seed).choice(next(iter(E.values())).shape[0], size=n, replace=False)
            for l in layers:
                X = E[l][sel].astype(np.float64)
                iso = Isomap(n_neighbors=args.isomap_neighbors, n_components=args.isomap_dims)
                Y = iso.fit_transform(X)
                np.save(os.path.join(args.out_dir, f"isomap_{tt}_layer{l}.npy"), Y.astype(np.float32))

    json_dump(results, os.path.join(args.out_dir, "exp3_anisotropy_results.json"))
    print(f"[done] wrote {os.path.join(args.out_dir, 'exp3_anisotropy_results.json')}")


if __name__ == "__main__":
    main()
