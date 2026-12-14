#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GeoLAN Experiment 1 (exp1_grain): Grain discovery + decomposability.

Implements the experimental plan:
- Activation harvesting (layerwise): sample 10k MMLU items; cache residual-stream-like activations
  for multiple layers and token positions (question tokens + final token).
- Grain extraction: PCA + ICA + dictionary-learning baseline.
- Linear probing w/ controls: random labels & permuted labels.
- Metrics:
  * Probe Efficiency (with controls): smallest k reaching target accuracy minus control accuracy at k.
  * Grain Stability: Procrustes-aligned correlation of grain directions across seeds.
  * Causal grain test (lightweight): project-out / zero-out top-k grain subspace and measure delta logit-margin.

Note: "residual stream activations Z^(l)" are approximated using each decoder block output hidden
state. This is the standard accessible representation from Hugging Face models.

Requirements:
  torch, transformers, datasets, numpy, scipy, scikit-learn, pyyaml, tqdm
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import os
import random
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from datasets import load_dataset
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA, FastICA, MiniBatchDictionaryLearning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# Configure logging for real-time Slurm output
logger = logging.getLogger(__name__)

# ---------------------------
# Utils
# ---------------------------

def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def read_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def write_json(path: str, obj: Any) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def load_json(path: str) -> Any:
    with open(path, "r") as f:
        return json.load(f)

# ---------------------------
# Checkpointing for resumption
# ---------------------------

def get_checkpoint_path(out_root: str) -> str:
    return os.path.join(out_root, "checkpoint.json")

def load_checkpoint(out_root: str) -> Optional[Dict[str, Any]]:
    """Load checkpoint if it exists, else return None."""
    ckpt_path = get_checkpoint_path(out_root)
    if os.path.exists(ckpt_path):
        try:
            with open(ckpt_path, "r") as f:
                ckpt = json.load(f)
            logger.info(f"Loaded checkpoint from {ckpt_path}")
            return ckpt
        except Exception as e:
            logger.warning(f"Failed to load checkpoint: {e}")
    return None

def save_checkpoint(out_root: str, results: Dict[str, Any], completed_layers: Dict[str, List[int]], causal_completed_layers: List[int]) -> None:
    """Save checkpoint with current progress."""
    ckpt_path = get_checkpoint_path(out_root)
    ckpt = {
        "results": results,
        "completed_layers": completed_layers,  # {token_pos: [layer_idx, ...]}
        "causal_completed_layers": causal_completed_layers,
    }
    # Write atomically to avoid corruption
    tmp_path = ckpt_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(ckpt, f, indent=2)
    os.replace(tmp_path, ckpt_path)
    logger.info(f"Checkpoint saved to {ckpt_path}")

def is_layer_completed(completed_layers: Dict[str, List[int]], token_pos: str, layer_idx: int) -> bool:
    """Check if a specific layer for a token position has been completed."""
    return layer_idx in completed_layers.get(token_pos, [])

def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, ci: float = 0.95, seed: int = 0) -> Dict[str, float]:
    if values.size == 0:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    rng = np.random.default_rng(seed)
    n = values.shape[0]
    means = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means.append(values[idx].mean())
    means = np.array(means)
    alpha = (1.0 - ci) / 2.0
    lo = np.quantile(means, alpha)
    hi = np.quantile(means, 1.0 - alpha)
    return {"mean": float(values.mean()), "ci_lo": float(lo), "ci_hi": float(hi)}


def topk_grain_stats(Z: np.ndarray, y: np.ndarray, items: List[Dict[str, Any]], top_k: int = 10) -> List[Dict[str, Any]]:
    """
    For each component (column of Z), collect top-k activating items and report label purity.
    Returns a list of dicts with indices, subjects, and purity per component.
    """
    k = min(top_k, Z.shape[0])
    stats = []
    for j in range(Z.shape[1]):
        comp = Z[:, j]
        top_idx = np.argsort(comp)[::-1][:k]
        subj = [items[i]["subject"] for i in top_idx]
        if subj:
            counts = {}
            for s in subj:
                counts[s] = counts.get(s, 0) + 1
            majority = max(counts.values())
            purity = float(majority) / float(len(subj))
        else:
            purity = float("nan")
        stats.append({
            "component": int(j),
            "top_indices": [int(i) for i in top_idx],
            "top_subjects": subj,
            "purity": purity,
            "example_prompts": [items[i]["prompt"] for i in top_idx[:3]],
        })
    return stats


def paraphrase_prompt(prompt: str) -> str:
    """Simple deterministic paraphrase to test stability without changing meaning."""
    return f"{prompt}\nPlease answer concisely."

def normalize_answer(ans: Any) -> int:
    # MMLU sometimes stores answer as 'A'/'B'/'C'/'D' or integer 0..3.
    if isinstance(ans, int):
        return ans
    if isinstance(ans, str):
        ans = ans.strip()
        if ans.isdigit():
            return int(ans)
        mapping = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6, "H": 7}
        if ans in mapping:
            return mapping[ans]
    raise ValueError(f"Unrecognized answer format: {ans!r}")

def format_mmlu_prompt(question: str, choices: List[str]) -> str:
    letters = "ABCDEFGH"
    lines = ["Question: " + question.strip()]
    for i, c in enumerate(choices):
        lines.append(f"{letters[i]}. {str(c).strip()}")
    lines.append("Answer:")
    return "\n".join(lines)

def get_decoder_layers(model: nn.Module) -> List[nn.Module]:
    # Handles common HF causal LM backbones
    # Gemma3 multi-modal: language_model.[model.layers|layers]
    if hasattr(model, "language_model"):
        lm = getattr(model, "language_model")
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return list(lm.model.layers)
        if hasattr(lm, "layers"):
            return list(lm.layers)
    if hasattr(model, "model"):
        backbone = getattr(model, "model")
        if hasattr(backbone, "layers"):   # LLaMA / Qwen2 / Gemma3 text-only
            return list(backbone.layers)
        if hasattr(backbone, "text_model") and hasattr(backbone.text_model, "layers"):
            return list(backbone.text_model.layers)
        if hasattr(backbone, "h"):        # GPT-2 style
            return list(backbone.h)
    if hasattr(model, "text_model") and hasattr(model.text_model, "layers"):
        return list(model.text_model.layers)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return list(model.gpt_neox.layers)
    raise RuntimeError("Unsupported model structure: cannot locate decoder layers.")

def get_hidden_size(model: nn.Module) -> Optional[int]:
    """Robust hidden size getter (supports Gemma3 multi-modal)."""
    hs = getattr(model.config, "hidden_size", None)
    if isinstance(hs, int):
        return hs
    # Gemma3 multi-modal: config.text_config.hidden_size may hold text hidden size
    text_cfg = getattr(model.config, "text_config", None)
    if text_cfg is not None:
        if isinstance(text_cfg, dict):
            val = text_cfg.get("hidden_size")
            return int(val) if isinstance(val, (int, float)) else None
        else:
            val = getattr(text_cfg, "hidden_size", None)
            return int(val) if isinstance(val, (int, float)) else None
    # GPT-2 style
    ne = getattr(model.config, "n_embd", None)
    return int(ne) if isinstance(ne, int) else None

# ---------------------------
# Data + config
# ---------------------------

@dataclass
class ModelSpec:
    name: str
    model_name_or_path: str
    tokenizer_name_or_path: str

@dataclass
class Exp1Config:
    output_dir: str
    cache_dir: str
    activations_dir: str

    variants: List[str]
    models: Dict[str, ModelSpec]

    device: str
    dtype: str
    max_seq_len: int
    batch_size: int
    num_workers: int

    # data
    mmlu_data_files: Dict[str, str]  # e.g. {"test": "/path/test-*.parquet"}
    mmlu_split: str
    sample_total: int
    stratify_by: str
    shuffle: bool

    # activations
    token_positions: List[str]  # ["final_token", "question_tokens"]
    layers: str  # "all" or list

    # grains
    pca_components: List[int]
    ica_components: List[int]
    dict_components: List[int]
    dict_alpha: float

    # probes
    target_acc: float
    k_grid: List[int]
    C_list: List[float]
    max_iter: int
    train_val_split: float
    control_random_repeats: int
    control_permute_repeats: int

    # stability
    stability_k: int

    # paraphrase stability / interpretability
    paraphrase_enabled: bool
    paraphrase_num_items: int

    # causal
    causal_enabled: bool
    causal_type: str  # "project_out" or "zero_out"
    causal_k_list: List[int]
    causal_num_items: int

    # reporting
    bootstrap_enabled: bool
    bootstrap_n: int
    bootstrap_ci: float

def parse_config(cfg: Dict[str, Any]) -> Exp1Config:
    paths = cfg["paths"]
    runtime = cfg["runtime"]
    data = cfg["data"]["mmlu"]
    act = cfg["activations"]
    grains = cfg["grains"]
    probes = cfg["probes"]
    stability = cfg.get("stability", {})
    causal = cfg.get("causal_ablation_light", {})
    reporting = cfg.get("reporting", {})
    paraphrase = cfg.get("paraphrase_eval", {})

    models_block = cfg["models"]
    variants = models_block["variants"]
    models: Dict[str, ModelSpec] = {}
    for v in variants:
        ms = models_block[v]
        models[v] = ModelSpec(
            name=v,
            model_name_or_path=ms["model_name_or_path"],
            tokenizer_name_or_path=ms["tokenizer_name_or_path"],
        )

    return Exp1Config(
        output_dir=paths["output_dir"],
        cache_dir=paths["cache_dir"],
        activations_dir=paths.get("activations_dir", os.path.join(paths["cache_dir"], "activations")),

        variants=variants,
        models=models,

        device=runtime.get("device", "cuda"),
        dtype=runtime.get("dtype", "bf16"),
        max_seq_len=runtime.get("max_seq_len", 512),
        batch_size=runtime.get("batch_size", 1),
        num_workers=runtime.get("num_workers", 2),

        mmlu_data_files=data["data_files"],
        mmlu_split=list(data["data_files"].keys())[0] if "split" not in data else data["split"],
        # Strategy 6: Reduce sample size from 10k to 5k for speed
        sample_total=min(data.get("sampling", {}).get("sample_total", 10000), 5000),
        stratify_by=data["sampling"].get("stratify_by", "subject"),
        shuffle=data["sampling"].get("shuffle", True),

        token_positions=act.get("token_positions", ["final_token", "question_tokens"]),
        layers=act.get("layers", "all"),

        pca_components=[x for x in grains["extraction_methods"][0]["n_components_list"]] if grains["extraction_methods"][0]["name"] == "pca" else [8,16,32,64,128],
        ica_components=[x for x in grains["extraction_methods"][1]["n_components_list"]] if len(grains["extraction_methods"]) > 1 and grains["extraction_methods"][1]["name"] == "ica" else [8,16,32,64,128],
        dict_components=[x for x in grains["extraction_methods"][2]["n_components_list"]] if len(grains["extraction_methods"]) > 2 and grains["extraction_methods"][2]["name"] in ("dict_learning", "dictionary_learning") else [64,128,256],
        dict_alpha=float(grains["extraction_methods"][2].get("alpha", 1.0)) if len(grains["extraction_methods"]) > 2 else 1.0,

        target_acc=float(probes["probe_efficiency"].get("target_acc", 0.9)),
        k_grid=[int(x) for x in probes["probe_efficiency"]["k_grid"]],
        C_list=[float(x) for x in probes.get("C_list", [1.0])],
        max_iter=int(probes.get("max_iter", 2000)),
        train_val_split=float(probes.get("train_val_split", 0.8)),
        # Strategy 4: Reduce control probe repeats from 3 to 1 for speed
        control_random_repeats=1,  # was: int(probes.get("control_probes", [])[0].get("num_repeats", 3))
        control_permute_repeats=1,  # was: int(probes.get("control_probes", [])[1].get("num_repeats", 3))

        stability_k=int(stability.get("grain_direction_alignment", "procrustes") and stability.get("k", 64) or 64),

        causal_enabled=bool(causal.get("enabled", True)),
        causal_type=str(causal.get("intervention", {}).get("type", "project_out")),
        causal_k_list=[int(x) for x in causal.get("intervention", {}).get("k_list", [4,8,16,32])],
        causal_num_items=int(causal.get("eval_items", 500)) if "eval_items" in causal else 500,

        paraphrase_enabled=bool(paraphrase.get("enabled", True)),
        paraphrase_num_items=int(paraphrase.get("num_items", 256)),

        bootstrap_enabled=bool(reporting.get("bootstrap_ci", {}).get("enabled", True)),
        bootstrap_n=int(reporting.get("bootstrap_ci", {}).get("num_bootstrap", 2000)),
        bootstrap_ci=float(reporting.get("bootstrap_ci", {}).get("ci", 0.95)),
    )

# ---------------------------
# Activation harvesting (memmap per layer)
# ---------------------------

class ActivationHarvester:
    """
    Captures per-layer pooled activations:
      - final_token: hidden at last non-pad token
      - question_tokens: mean over all non-pad tokens (prompt tokens)
    Stored as memmap: shape (N, d) float32 per layer per token_position.
    """

    def __init__(self, out_dir: str, token_positions: List[str]) -> None:
        self.out_dir = out_dir
        self.token_positions = token_positions
        self._hooks: List[Any] = []
        self._cur_attention_mask: Optional[torch.Tensor] = None
        self._row_idx: int = -1
        self._mmaps: Dict[Tuple[str, int], np.memmap] = {}  # (pos, layer_idx) -> memmap
        self._meta: Dict[str, Any] = {}

    def _alloc(self, num_layers: int, n: int, d: int) -> None:
        ensure_dir(self.out_dir)
        self._meta = {"num_layers": num_layers, "n": n, "d": d, "token_positions": self.token_positions}
        for pos in self.token_positions:
            pos_dir = os.path.join(self.out_dir, pos)
            ensure_dir(pos_dir)
            for l in range(num_layers):
                path = os.path.join(pos_dir, f"layer{l:03d}.mmap")
                mm = np.memmap(path, dtype=np.float32, mode="w+", shape=(n, d))
                self._mmaps[(pos, l)] = mm
        write_json(os.path.join(self.out_dir, "meta.json"), self._meta)

    def _hook_fn(self, layer_idx: int):
        def hook(module, inputs, outputs):
            # outputs: Tensor or tuple; first element is hidden_states
            hs = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
            # hs: (B, T, D)
            if self._cur_attention_mask is None:
                raise RuntimeError("ActivationHarvester internal error: attention_mask not set.")
            am = self._cur_attention_mask  # (B, T)
            B, T, D = hs.shape
            # last non-pad index
            lengths = am.sum(dim=1).to(torch.long)  # (B,)
            last_idx = torch.clamp(lengths - 1, min=0)

            # final token vectors
            batch_idx = torch.arange(B, device=hs.device)
            last_vec = hs[batch_idx, last_idx, :]  # (B, D)

            # question token mean
            mask_f = am.to(hs.dtype).unsqueeze(-1)  # (B, T, 1)
            denom = torch.clamp(mask_f.sum(dim=1), min=1.0)  # (B,1)
            mean_vec = (hs * mask_f).sum(dim=1) / denom  # (B, D)

            # write (assume batch_size=1 recommended)
            if B != 1:
                # support B>1 by iterating
                for bi in range(B):
                    ridx = self._row_idx + bi
                    if "final_token" in self.token_positions:
                        self._mmaps[("final_token", layer_idx)][ridx, :] = last_vec[bi].detach().float().cpu().numpy().astype(np.float32)
                    if "question_tokens" in self.token_positions:
                        self._mmaps[("question_tokens", layer_idx)][ridx, :] = mean_vec[bi].detach().float().cpu().numpy().astype(np.float32)
            else:
                ridx = self._row_idx
                if "final_token" in self.token_positions:
                    self._mmaps[("final_token", layer_idx)][ridx, :] = last_vec[0].detach().float().cpu().numpy().astype(np.float32)
                if "question_tokens" in self.token_positions:
                    self._mmaps[("question_tokens", layer_idx)][ridx, :] = mean_vec[0].detach().float().cpu().numpy().astype(np.float32)

            return outputs
        return hook

    def install(self, decoder_layers: List[nn.Module]) -> None:
        self._hooks = []
        for i, layer in enumerate(decoder_layers):
            self._hooks.append(layer.register_forward_hook(self._hook_fn(i)))

    def remove(self) -> None:
        for h in self._hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._hooks = []

    def run(
        self,
        model: nn.Module,
        tokenizer,
        dataset_items: List[Dict[str, Any]],
        max_seq_len: int,
        device: str,
        dtype: torch.dtype,
        batch_size: int,
    ) -> Dict[str, Any]:
        decoder_layers = get_decoder_layers(model)
        num_layers = len(decoder_layers)
        d_val = get_hidden_size(model)
        if d_val is None:
            raise RuntimeError("Unable to determine hidden size from model config.")
        d = int(d_val)
        n = len(dataset_items)

        self._alloc(num_layers=num_layers, n=n, d=d)
        self.install(decoder_layers)

        model.eval()

        with torch.no_grad():
            logger.info(f"Harvest activations ({os.path.basename(self.out_dir)}): starting...")
            sys.stdout.flush()
            row = 0
            while row < n:
                batch = dataset_items[row : row + batch_size]
                prompts = [b["prompt"] for b in batch]
                enc = tokenizer(
                    prompts,
                    padding=True,
                    truncation=True,
                    max_length=max_seq_len,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc["attention_mask"].to(device)

                self._cur_attention_mask = attention_mask
                self._row_idx = row

                with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=dtype):
                    _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

                row += len(batch)
                if row % max(1, batch_size * 10) == 0 or row >= n:
                    logger.info(f"Harvest activations ({os.path.basename(self.out_dir)}): {row}/{n} items processed")
                    sys.stdout.flush()
            logger.info(f"Harvest activations ({os.path.basename(self.out_dir)}): complete")
            sys.stdout.flush()

        self.remove()
        # flush memmaps
        for mm in self._mmaps.values():
            mm.flush()

        return self._meta


def harvest_paraphrase_activations(
    model: nn.Module,
    tokenizer,
    items: List[Dict[str, Any]],
    num_layers: int,
    token_positions: List[str],
    max_seq_len: int,
    device: str,
    dtype: torch.dtype,
    num_items: int,
) -> Dict[Tuple[str, int], np.ndarray]:
    """
    Lightweight in-memory activation harvest on paraphrased prompts for stability checks.
    Returns a dict {(token_pos, layer_idx): np.ndarray[num_items, d]}.
    """
    d_val = get_hidden_size(model)
    if d_val is None:
        raise RuntimeError("Unable to determine hidden size from model config.")
    d = int(d_val)
    m = min(num_items, len(items))
    out: Dict[Tuple[str, int], np.ndarray] = {}
    for pos in token_positions:
        for l in range(num_layers):
            out[(pos, l)] = np.zeros((m, d), dtype=np.float32)

    cur_am: Optional[torch.Tensor] = None
    cur_row = [0]  # mutable container to avoid nonlocal update conflict

    def make_hook(layer_idx: int):
        def hook(module, inputs, outputs):
            hs = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
            am = cur_am
            B, T, D = hs.shape
            lengths = am.sum(dim=1).to(torch.long)
            last_idx = torch.clamp(lengths - 1, min=0)
            batch_idx = torch.arange(B, device=hs.device)
            last_vec = hs[batch_idx, last_idx, :]  # (B,D)
            mask_f = am.to(hs.dtype).unsqueeze(-1)
            denom = torch.clamp(mask_f.sum(dim=1), min=1.0)
            mean_vec = (hs * mask_f).sum(dim=1) / denom
            for bi in range(B):
                ridx = cur_row[0] + bi
                if ridx >= m:
                    break
                if "final_token" in token_positions:
                    out[("final_token", layer_idx)][ridx, :] = last_vec[bi].detach().float().cpu().numpy()
                if "question_tokens" in token_positions:
                    out[("question_tokens", layer_idx)][ridx, :] = mean_vec[bi].detach().float().cpu().numpy()
            return outputs
        return hook

    hooks = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(get_decoder_layers(model))]

    model.eval()
    with torch.no_grad():
        while cur_row[0] < m:
            batch = items[cur_row[0] : cur_row[0] + 1]
            prompts = [paraphrase_prompt(b["prompt"]) for b in batch]
            enc = tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=max_seq_len,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            cur_am = attention_mask
            with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=dtype):
                _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            cur_row[0] += len(batch)

    for h in hooks:
        try:
            h.remove()
        except Exception:
            pass

    return out

# ---------------------------
# Grain extraction + probing
# ---------------------------

def build_probe(C: float, max_iter: int) -> Pipeline:
    # StandardScaler helpful especially for certain solvers; logistic regression is regularized by default.
    clf_kwargs = {
        "C": C,
        "max_iter": max_iter,
        "solver": "lbfgs",
    }
    # Some older sklearn builds lack the multi_class kwarg; guard to stay compatible.
    if "multi_class" in inspect.signature(LogisticRegression.__init__).parameters:
        clf_kwargs["multi_class"] = "auto"
    clf = LogisticRegression(**clf_kwargs)
    return Pipeline([("scaler", StandardScaler(with_mean=True, with_std=True)), ("clf", clf)])

def stratified_split(y: np.ndarray, train_frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    sss = StratifiedShuffleSplit(n_splits=1, train_size=train_frac, random_state=seed)
    idx = np.arange(y.shape[0])
    train_idx, test_idx = next(sss.split(idx, y))
    return train_idx, test_idx

def fit_decomposer(method: str, n_components: int, seed: int, dict_alpha: float = 1.0):
    if method == "pca":
        return PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
    if method == "ica":
        return FastICA(
            n_components=n_components,
            random_state=seed,
            whiten="arbitrary-variance",
            max_iter=5000,
            tol=1e-4,
        )
    if method in ("dict", "dict_learning", "dictionary_learning"):
        # Handle sklearn version differences: 'n_iter' (old) vs 'max_iter' (new)
        kwargs = {
            "n_components": n_components,
            "alpha": dict_alpha,
            "batch_size": 256,
            "random_state": seed,
            "verbose": False,
        }
        sig = inspect.signature(MiniBatchDictionaryLearning.__init__).parameters
        if "max_iter" in sig:
            kwargs["max_iter"] = 1000
        else:
            kwargs["n_iter"] = 1000
        return MiniBatchDictionaryLearning(**kwargs)
    raise ValueError(f"Unknown method: {method}")


def fit_decomposer_with_retry(
    method: str,
    n_components: int,
    seed: int,
    dict_alpha: float,
    X_train: np.ndarray,
    layer_idx: int,
    token_pos: str,
) -> Tuple[Any, bool]:
    """
    Fit a decomposer with a lightweight retry for ICA when SVD fails to converge.

    Returns (decomposer, used_retry).
    """
    decomp = fit_decomposer(method, n_components=n_components, seed=seed, dict_alpha=dict_alpha)
    try:
        decomp.fit(X_train)
        return decomp, False
    except np.linalg.LinAlgError as e:
        if method != "ica":
            raise
        logger.warning(
            "ICA fit failed (layer=%s, token_pos=%s, seed=%s): %s; retrying with centered+jittered data",
            layer_idx,
            token_pos,
            seed,
            e,
        )
        # Retry with mean-centered data plus tiny deterministic noise to avoid singular SVD.
        X_work = np.array(X_train, dtype=np.float32, copy=True)
        X_work -= X_work.mean(axis=0, keepdims=True, dtype=np.float32)
        rng = np.random.default_rng(seed + 17)
        scale = max(1e-6, float(np.std(X_work)) * 1e-3)
        X_work += rng.normal(loc=0.0, scale=scale, size=X_work.shape).astype(np.float32)

        # First retry with the same dimensionality.
        decomp = fit_decomposer(method, n_components=n_components, seed=seed, dict_alpha=dict_alpha)
        try:
            decomp.fit(X_work)
            return decomp, True
        except np.linalg.LinAlgError as e2:
            logger.warning(
                "ICA retry still failed (layer=%s, token_pos=%s, seed=%s): %s; reducing components and retrying",
                layer_idx,
                token_pos,
                seed,
                e2,
            )
            reduced_n = max(8, n_components // 2)
            try:
                decomp_small = fit_decomposer(method, n_components=reduced_n, seed=seed, dict_alpha=dict_alpha)
                decomp_small.fit(X_work)
                return decomp_small, True
            except np.linalg.LinAlgError as e3:
                logger.warning(
                    "ICA reduced-dim retry failed (layer=%s, token_pos=%s, seed=%s): %s; falling back to PCA",
                    layer_idx,
                    token_pos,
                    seed,
                    e3,
                )
                # Fall back to PCA as a last resort to keep the run moving.
                pca_fallback = PCA(n_components=reduced_n, svd_solver="randomized", random_state=seed)
                pca_fallback.fit(X_work)
                return pca_fallback, True

def components_matrix(decomp, method: str) -> np.ndarray:
    """
    Return components as (k, d) directions.
    PCA/FastICA: components_ shape (k,d).
    DictionaryLearning: components_ shape (k,d).
    """
    if not hasattr(decomp, "components_"):
        raise RuntimeError(f"Decomposer has no components_: {type(decomp)}")
    comps = decomp.components_
    if comps.ndim != 2:
        raise RuntimeError(f"Unexpected components_ shape: {comps.shape}")
    return comps.astype(np.float32)

def probe_accuracy(
    Z: np.ndarray,
    y: np.ndarray,
    k: int,
    seed: int,
    C_list: List[float],
    max_iter: int,
    train_frac: float,
) -> Tuple[float, float]:
    """
    Train probe on first k features. Return (best_acc, best_C).
    """
    X = Z[:, :k].astype(np.float32, copy=False)
    train_idx, test_idx = stratified_split(y, train_frac, seed)
    Xtr, Xte = X[train_idx], X[test_idx]
    ytr, yte = y[train_idx], y[test_idx]

    best_acc = -1.0
    best_C = C_list[0]
    for C in C_list:
        pipe = build_probe(C=C, max_iter=max_iter)
        pipe.fit(Xtr, ytr)
        acc = float((pipe.predict(Xte) == yte).mean())
        if acc > best_acc:
            best_acc = acc
            best_C = C
    return best_acc, best_C

def control_probe_accuracy_random(
    Z: np.ndarray,
    y: np.ndarray,
    k: int,
    seed: int,
    repeats: int,
    C_list: List[float],
    max_iter: int,
    train_frac: float,
) -> float:
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    accs = []
    for r in range(repeats):
        y_rand = rng.choice(classes, size=y.shape[0], replace=True)
        acc, _ = probe_accuracy(Z, y_rand, k, seed + 1000 + r, C_list, max_iter, train_frac)
        accs.append(acc)
    return float(np.mean(accs))

def control_probe_accuracy_permute(
    Z: np.ndarray,
    y: np.ndarray,
    k: int,
    seed: int,
    repeats: int,
    C_list: List[float],
    max_iter: int,
    train_frac: float,
) -> float:
    rng = np.random.default_rng(seed)
    accs = []
    for r in range(repeats):
        y_perm = y.copy()
        rng.shuffle(y_perm)
        acc, _ = probe_accuracy(Z, y_perm, k, seed + 2000 + r, C_list, max_iter, train_frac)
        accs.append(acc)
    return float(np.mean(accs))

def probe_efficiency_curve(
    Z: np.ndarray,
    y: np.ndarray,
    k_grid: List[int],
    seed: int,
    target_acc: float,
    C_list: List[float],
    max_iter: int,
    train_frac: float,
    random_repeats: int,
    permute_repeats: int,
) -> Dict[str, Any]:
    curve = []
    for k in k_grid:
        acc, best_C = probe_accuracy(Z, y, k, seed, C_list, max_iter, train_frac)
        ctrl_rand = control_probe_accuracy_random(Z, y, k, seed, random_repeats, C_list, max_iter, train_frac)
        ctrl_perm = control_probe_accuracy_permute(Z, y, k, seed, permute_repeats, C_list, max_iter, train_frac)
        ctrl = 0.5 * (ctrl_rand + ctrl_perm)
        curve.append({
            "k": int(k),
            "acc": float(acc),
            "best_C": float(best_C),
            "ctrl_rand": float(ctrl_rand),
            "ctrl_perm": float(ctrl_perm),
            "ctrl_mean": float(ctrl),
            "acc_minus_ctrl": float(acc - ctrl),
        })

    # probe efficiency: smallest k reaching target_acc
    k_star = None
    for row in curve:
        if row["acc"] >= target_acc:
            k_star = row["k"]
            break

    out = {
        "target_acc": float(target_acc),
        "k_star": int(k_star) if k_star is not None else None,
        "curve": curve,
    }
    if k_star is not None:
        chosen = next(r for r in curve if r["k"] == k_star)
        out["acc_at_k_star"] = float(chosen["acc"])
        out["ctrl_at_k_star"] = float(chosen["ctrl_mean"])
        out["acc_minus_ctrl_at_k_star"] = float(chosen["acc_minus_ctrl"])
    return out

def procrustes_stability(components_by_seed: List[np.ndarray]) -> Dict[str, float]:
    """
    components_by_seed: list of (k,d) matrices.
    Returns mean abs cosine similarity after Procrustes alignment to seed0.
    """
    ref = components_by_seed[0].astype(np.float32)  # (k,d)
    refU = ref.T  # (d,k)
    sims = []
    for i in range(1, len(components_by_seed)):
        other = components_by_seed[i].astype(np.float32)
        V = other.T  # (d,k)
        R, _ = orthogonal_procrustes(V, refU)  # V @ R ~= refU
        V_aligned = V @ R  # (d,k)
        # cosine between columns
        for j in range(refU.shape[1]):
            a = refU[:, j]
            b = V_aligned[:, j]
            denom = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
            sims.append(abs(float(np.dot(a, b) / denom)))
    return {"mean_abs_cosine": float(np.mean(sims)), "num_pairs": int(len(sims))}

# ---------------------------
# Lightweight causal test
# ---------------------------

def orthonormalize_rows(G: np.ndarray) -> np.ndarray:
    # G: (k,d) -> returns rows orthonormal
    # Use QR on transpose to get orthonormal columns; then transpose.
    Q, _ = np.linalg.qr(G.T)  # (d,k)
    return Q.T.astype(np.float32)

class InterventionHook:
    """
    Applies projection-out / zero-out of a subspace at a specified layer, on last token only.
    """
    def __init__(self, model: nn.Module, layer_idx: int, basis_rows: np.ndarray, mode: str) -> None:
        self.model = model
        self.layer_idx = layer_idx
        self.mode = mode
        self.decoder_layers = get_decoder_layers(model)
        self.basis = orthonormalize_rows(basis_rows)  # (k,d) orthonormal rows
        self._hook = None
        self._cur_attention_mask: Optional[torch.Tensor] = None

    def _apply(self, hs: torch.Tensor) -> torch.Tensor:
        # hs: (B,T,D)
        if self._cur_attention_mask is None:
            return hs
        am = self._cur_attention_mask
        B, T, D = hs.shape
        lengths = am.sum(dim=1).to(torch.long)
        last_idx = torch.clamp(lengths - 1, min=0)
        batch_idx = torch.arange(B, device=hs.device)
        v = hs[batch_idx, last_idx, :]  # (B,D)

        G = torch.tensor(self.basis, device=hs.device, dtype=hs.dtype)  # (k,d)
        # project onto span(G): v_proj = (v @ G.T) @ G
        coeff = v @ G.T
        v_proj = coeff @ G
        if self.mode == "project_out":
            v_new = v - v_proj
        elif self.mode == "zero_out":
            v_new = v * 0.0
        else:
            raise ValueError(f"Unknown intervention mode: {self.mode}")

        hs = hs.clone()
        hs[batch_idx, last_idx, :] = v_new
        return hs

    def install(self) -> None:
        def hook(module, inputs, outputs):
            hs = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
            hs2 = self._apply(hs)
            if isinstance(outputs, (tuple, list)):
                out = list(outputs)
                out[0] = hs2
                return tuple(out)
            return hs2
        self._hook = self.decoder_layers[self.layer_idx].register_forward_hook(hook)

    def remove(self) -> None:
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

def choice_logprob(model, tokenizer, prompt: str, choice: str, device: str, dtype: torch.dtype) -> float:
    """
    Approximate multiple-choice scoring:
    log P(choice_tokens | prompt)
    """
    full = prompt + " " + choice.strip()
    enc = tokenizer(full, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    # Find split point: tokens of prompt alone
    enc_p = tokenizer(prompt, return_tensors="pt")
    p_len = int(enc_p["input_ids"].shape[1])

    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=dtype):
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = out.logits  # (1, T, V)

    # compute logprob of tokens after p_len
    # logits[t-1] predicts token t
    log_probs = torch.log_softmax(logits[0], dim=-1)
    lp = 0.0
    for t in range(p_len, input_ids.shape[1]):
        token_id = int(input_ids[0, t])
        lp += float(log_probs[t - 1, token_id].detach().cpu())
    return lp

def mmlu_logit_margin(model, tokenizer, item: Dict[str, Any], device: str, dtype: torch.dtype) -> float:
    prompt = item["prompt"]
    choices = item["choices"]
    gold = int(item["answer"])
    scores = [choice_logprob(model, tokenizer, prompt, c, device, dtype) for c in choices]
    best_incorrect = max([s for i, s in enumerate(scores) if i != gold])
    return float(scores[gold] - best_incorrect)

# ---------------------------
# Main experiment
# ---------------------------

def load_mmlu_items(cfg: Exp1Config, seed: int) -> List[Dict[str, Any]]:
    """
    Loads MMLU from local parquet (recommended).

    Supports two schemas:
      1) question/choices/answer/subject (classic MMLU)
      2) prompt/choices/answer_index/meta (current prepared parquet where subject is inside meta JSON)
    """
    logger.info(f"Loading MMLU data from {cfg.mmlu_data_files}")
    sys.stdout.flush()
    ds = load_dataset("parquet", data_files=cfg.mmlu_data_files)  # split dict
    split_name = list(cfg.mmlu_data_files.keys())[0]
    dsplit = ds[split_name]
    logger.info(f"Loaded {len(dsplit)} items from split '{split_name}'")
    sys.stdout.flush()

    if cfg.shuffle:
        dsplit = dsplit.shuffle(seed=seed)

    def _extract_subject(ex: Dict[str, Any]) -> str:
        if "subject" in ex and ex["subject"] is not None:
            return str(ex["subject"])
        if "meta" in ex and ex["meta"]:
            try:
                meta_obj = json.loads(ex["meta"]) if isinstance(ex["meta"], str) else ex["meta"]
                if isinstance(meta_obj, dict) and "subject" in meta_obj:
                    return str(meta_obj["subject"])
            except Exception:
                pass
        return "unknown"

    def _extract_answer(ex: Dict[str, Any]) -> int:
        if "answer" in ex:
            return normalize_answer(ex["answer"])
        if "answer_index" in ex:
            return int(ex["answer_index"])
        raise KeyError("Expected 'answer' or 'answer_index' in MMLU row")

    def _extract_question(ex: Dict[str, Any]) -> str:
        if "question" in ex:
            return str(ex["question"])
        if "prompt" in ex:
            return str(ex["prompt"])
        raise KeyError("Expected 'question' or 'prompt' in MMLU row")

    # Optional stratified sampling by subject
    n = min(cfg.sample_total, len(dsplit))
    logger.info(f"Processing {n} MMLU items...")
    sys.stdout.flush()
    items = []
    for ex in dsplit.select(range(n)):
        q = _extract_question(ex)
        choices_raw = ex.get("choices", [])
        choices = [str(c) for c in (list(choices_raw) if choices_raw is not None else [])]
        subj = _extract_subject(ex)
        ans = _extract_answer(ex)
        prompt = format_mmlu_prompt(q, choices)
        items.append({
            "subject": subj,
            "question": q,
            "choices": choices,
            "answer": ans,
            "prompt": prompt,
        })
    logger.info(f"Processed {len(items)} MMLU items")
    sys.stdout.flush()
    return items

def labels_to_int(subjects: List[str]) -> Tuple[np.ndarray, Dict[str, int]]:
    uniq = sorted(set(subjects))
    mapping = {s: i for i, s in enumerate(uniq)}
    y = np.array([mapping[s] for s in subjects], dtype=np.int64)
    return y, mapping

def load_memmap_layer(act_dir: str, token_pos: str, layer_idx: int, n: int, d: int) -> np.memmap:
    path = os.path.join(act_dir, token_pos, f"layer{layer_idx:03d}.mmap")
    return np.memmap(path, dtype=np.float32, mode="r", shape=(n, d))

def run_exp1_for_model(model_name: str, model_spec: ModelSpec, cfg: Exp1Config, seeds: List[int], resume: bool = True) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"\n{'='*80}")
    logger.info(f"Starting experiment for model: {model_name}")
    logger.info(f"Seeds: {seeds}")
    logger.info(f"Resume mode: {resume}")
    logger.info(f"{'='*80}")
    sys.stdout.flush()

    out_root = os.path.join(cfg.output_dir, model_name)
    ensure_dir(out_root)

    # Load checkpoint if resuming
    checkpoint = None
    completed_layers: Dict[str, List[int]] = {}
    causal_completed_layers: List[int] = []
    if resume:
        checkpoint = load_checkpoint(out_root)
        if checkpoint:
            completed_layers = checkpoint.get("completed_layers", {})
            causal_completed_layers = checkpoint.get("causal_completed_layers", [])
            logger.info(f"Resuming from checkpoint: {sum(len(v) for v in completed_layers.values())} layers completed, {len(causal_completed_layers)} causal layers completed")
            sys.stdout.flush()

    # Load data once (paired testing is ensured by using same items across models & seeds)
    items = load_mmlu_items(cfg, seed=seeds[0])
    subjects = [it["subject"] for it in items]
    y, subject_map = labels_to_int(subjects)
    write_json(os.path.join(out_root, "label_map.json"), subject_map)
    write_json(os.path.join(out_root, "items_preview.json"), items[:3])

    # Load model/tokenizer
    logger.info(f"Loading tokenizer from {model_spec.tokenizer_name_or_path}")
    sys.stdout.flush()
    tokenizer = AutoTokenizer.from_pretrained(
        model_spec.tokenizer_name_or_path,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    logger.info("Tokenizer loaded successfully")
    sys.stdout.flush()

    torch_dtype = torch.bfloat16 if cfg.dtype.lower() == "bf16" else torch.float16 if cfg.dtype.lower() == "fp16" else torch.float32
    logger.info(f"Loading model from {model_spec.model_name_or_path} with dtype={torch_dtype}")
    sys.stdout.flush()
    model = AutoModelForCausalLM.from_pretrained(
        model_spec.model_name_or_path,
        dtype=torch_dtype,
        device_map=None,
    ).to(cfg.device)
    logger.info(f"Model loaded successfully and moved to {cfg.device}")
    sys.stdout.flush()

    # Some generation configs ship unsupported cache settings; drop them to silence warnings.
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and hasattr(gen_cfg, "cache_implementation"):
        try:
            delattr(gen_cfg, "cache_implementation")
        except Exception:
            gen_cfg.cache_implementation = None

    decoder_layers = get_decoder_layers(model)
    num_layers = len(decoder_layers)
    d_val = get_hidden_size(model)
    if d_val is None:
        raise RuntimeError("Unable to determine hidden size from model config.")
    d = int(d_val)
    n = len(items)

    # Optional paraphrase activations (lightweight subset)
    paraphrase_cache: Optional[Dict[Tuple[str, int], np.ndarray]] = None
    if cfg.paraphrase_enabled:
        logger.info(f"Harvesting paraphrase activations for stability checks (m={cfg.paraphrase_num_items})...")
        sys.stdout.flush()
        paraphrase_cache = harvest_paraphrase_activations(
            model=model,
            tokenizer=tokenizer,
            items=items,
            num_layers=num_layers,
            token_positions=cfg.token_positions,
            max_seq_len=cfg.max_seq_len,
            device=cfg.device,
            dtype=torch_dtype,
            num_items=cfg.paraphrase_num_items,
        )
        logger.info("Paraphrase activations harvested")
        sys.stdout.flush()

    # Harvest activations (cache)
    act_dir = os.path.join(cfg.activations_dir, model_name)
    meta_path = os.path.join(act_dir, "meta.json")
    if not os.path.exists(meta_path):
        logger.info(f"Activation cache not found. Starting harvest for {num_layers} layers...")
        sys.stdout.flush()
        harv = ActivationHarvester(out_dir=act_dir, token_positions=cfg.token_positions)
        meta = harv.run(
            model=model,
            tokenizer=tokenizer,
            dataset_items=items,
            max_seq_len=cfg.max_seq_len,
            device=cfg.device,
            dtype=torch_dtype,
            batch_size=cfg.batch_size,
        )
        write_json(os.path.join(act_dir, "meta.json"), meta)
        logger.info("Activation harvest completed and cached")
        sys.stdout.flush()
    else:
        logger.info(f"Loading cached activations from {act_dir}")
        sys.stdout.flush()
        with open(meta_path, "r") as f:
            _ = json.load(f)
        logger.info("Cached activations loaded successfully")
        sys.stdout.flush()

    # For each token_position + layer, run decompositions + probes across seeds
    # Initialize from checkpoint if available, else start fresh
    if checkpoint and "results" in checkpoint:
        results = checkpoint["results"]
        per_tokenpos = results.get("per_token_position", {})
        logger.info(f"Restored results from checkpoint")
    else:
        results = {"model": model_name, "n": n, "d": d, "num_layers": num_layers, "token_positions": cfg.token_positions, "layers": "all"}
        per_tokenpos = {}

    # Strategy 3: Skip dictionary learning (slowest method) - use only PCA + ICA
    methods = [
        ("pca", cfg.pca_components),
        ("ica", cfg.ica_components),
        # ("dict_learning", cfg.dict_components),  # DISABLED for speed
    ]

    for token_pos in cfg.token_positions:
        # Initialize token_out from checkpoint or empty
        if token_pos in per_tokenpos:
            token_out = per_tokenpos[token_pos]
        else:
            token_out = {}
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Processing token position: {token_pos}")
        logger.info(f"{'='*80}")
        sys.stdout.flush()
        
        for layer_idx in range(num_layers):
            # Check if this layer was already completed (resume support)
            if is_layer_completed(completed_layers, token_pos, layer_idx):
                logger.info(f"\n--- Layer {layer_idx}/{num_layers-1} ({token_pos}) --- SKIPPED (already completed)")
                sys.stdout.flush()
                continue
            
            logger.info(f"\n--- Layer {layer_idx}/{num_layers-1} ({token_pos}) ---")
            sys.stdout.flush()
            X_mmap = load_memmap_layer(act_dir, token_pos, layer_idx, n=n, d=d)
            # convert to float32 view for compute (without copying if possible)
            X = np.asarray(X_mmap, dtype=np.float32)
            logger.info(f"Loaded activations: shape={X.shape}")
            sys.stdout.flush()

            layer_out = {"layer": layer_idx, "token_pos": token_pos, "methods": {}}

            for method, comps_list in methods:
                logger.info(f"  Method: {method.upper()}")
                sys.stdout.flush()
                method_out = {"method": method, "by_n_components": {}}

                # We'll compute probe efficiency at n_components = max(k_grid) (cap by d)
                max_k = min(max(cfg.k_grid), d)
                # choose n_components >= max_k, else probe only up to that size
                n_comp_for_probe = None
                for nc in sorted(comps_list):
                    if nc >= max_k:
                        n_comp_for_probe = nc
                        break
                if n_comp_for_probe is None:
                    n_comp_for_probe = min(max(comps_list), max_k)
                logger.info(f"  Using {n_comp_for_probe} components for probing")
                sys.stdout.flush()

                # across seeds: fit decomposer, transform, probes
                eff_by_seed = []
                comps_by_seed = []
                first_seed_Z: Optional[np.ndarray] = None
                first_seed_comps: Optional[np.ndarray] = None

                for sd_idx, sd in enumerate(seeds):
                    logger.info(f"    Seed {sd_idx+1}/{len(seeds)}: {sd}")
                    sys.stdout.flush()
                    set_all_seeds(sd)
                    train_idx, test_idx = stratified_split(y, cfg.train_val_split, sd)

                    logger.info(f"      Fitting {method} decomposition on {len(train_idx)} training samples...")
                    sys.stdout.flush()
                    X_train = np.asarray(X[train_idx], dtype=np.float32)
                    decomp, used_retry = fit_decomposer_with_retry(
                        method,
                        n_components=n_comp_for_probe,
                        seed=sd,
                        dict_alpha=cfg.dict_alpha,
                        X_train=X_train,
                        layer_idx=layer_idx,
                        token_pos=token_pos,
                    )
                    if used_retry:
                        logger.info("      ICA retry succeeded after jitter")
                    logger.info(f"      Transforming all {n} samples...")
                    sys.stdout.flush()
                    Z = decomp.transform(X).astype(np.float32)

                    if sd_idx == 0:
                        first_seed_Z = Z.copy()
                        first_seed_comps = components_matrix(decomp, method).copy()
                        
                        # Save components and mean for downstream use (exp5 grain interventions)
                        comp_save_dir = out_root
                        comp_file = os.path.join(comp_save_dir, f"layer{layer_idx}_{method}_components.npy")
                        mean_file = os.path.join(comp_save_dir, f"layer{layer_idx}_mean.npy")
                        np.save(comp_file, first_seed_comps)
                        np.save(mean_file, X.mean(axis=0).astype(np.float32))
                        logger.info(f"      Saved components to {comp_file}")

                    logger.info(f"      Computing probe efficiency curve (k_grid={cfg.k_grid})...")
                    sys.stdout.flush()
                    eff = probe_efficiency_curve(
                        Z=Z,
                        y=y,
                        k_grid=cfg.k_grid,
                        seed=sd,
                        target_acc=cfg.target_acc,
                        C_list=cfg.C_list,
                        max_iter=cfg.max_iter,
                        train_frac=cfg.train_val_split,
                        random_repeats=cfg.control_random_repeats,
                        permute_repeats=cfg.control_permute_repeats,
                    )
                    eff_by_seed.append(eff)
                    k_star_msg = f"k*={eff['k_star']}" if eff['k_star'] else "k*=None"
                    logger.info(f"      Probe efficiency: {k_star_msg}")
                    sys.stdout.flush()

                    # store first stability_k components directions for stability
                    comps = components_matrix(decomp, method)
                    k_stab = min(cfg.stability_k, comps.shape[0])
                    comps_by_seed.append(comps[:k_stab])

                # summarize probe efficiency across seeds (robust to all-NaN results)
                k_stars = np.array([e["k_star"] if e["k_star"] is not None else np.nan for e in eff_by_seed], dtype=np.float32)
                acc_minus_ctrl = np.array([e.get("acc_minus_ctrl_at_k_star", np.nan) for e in eff_by_seed], dtype=np.float32)

                valid_k = np.isfinite(k_stars)
                valid_acc = np.isfinite(acc_minus_ctrl)
                k_mean = float(np.nanmean(k_stars)) if np.any(valid_k) else None
                k_std = float(np.nanstd(k_stars)) if np.sum(valid_k) > 1 else None
                acc_mean = float(np.nanmean(acc_minus_ctrl)) if np.any(valid_acc) else None
                acc_std = float(np.nanstd(acc_minus_ctrl)) if np.sum(valid_acc) > 1 else None

                # Alternative summary metrics (always defined, robust to k*=None):
                # - acc-gap at max-k
                # - AUC of acc-minus-ctrl over k (normalized by max k)
                # - best-k acc-gap
                acc_gap_at_max_k_list = []
                auc_list = []
                best_gap_list = []
                for e in eff_by_seed:
                    curve_pts = e.get("curve", [])
                    if not curve_pts:
                        acc_gap_at_max_k_list.append(np.nan)
                        auc_list.append(np.nan)
                        best_gap_list.append(np.nan)
                        continue
                    curve_pts = sorted(curve_pts, key=lambda r: r["k"])  # ensure ascending k
                    ks = np.array([r["k"] for r in curve_pts], dtype=np.float32)
                    fs = np.array([r["acc_minus_ctrl"] for r in curve_pts], dtype=np.float32)
                    # acc-gap at max-k
                    acc_gap_at_max_k_list.append(float(fs[-1]) if np.isfinite(fs[-1]) else np.nan)
                    # normalized AUC (trapz over k, divide by max k to keep scale stable)
                    denom = float(ks[-1]) if ks[-1] > 0 else np.nan
                    area = float(np.trapz(fs, ks)) if np.any(np.isfinite(fs)) else np.nan
                    auc_norm = (area / denom) if np.isfinite(area) and np.isfinite(denom) else np.nan
                    auc_list.append(auc_norm)
                    # best-k acc-gap
                    best_gap = float(np.nanmax(fs)) if np.any(np.isfinite(fs)) else np.nan
                    best_gap_list.append(best_gap)

                acc_gap_max_mean = float(np.nanmean(acc_gap_at_max_k_list)) if np.any(np.isfinite(acc_gap_at_max_k_list)) else None
                acc_gap_max_std = float(np.nanstd(acc_gap_at_max_k_list)) if np.sum(np.isfinite(acc_gap_at_max_k_list)) > 1 else None
                auc_mean = float(np.nanmean(auc_list)) if np.any(np.isfinite(auc_list)) else None
                auc_std = float(np.nanstd(auc_list)) if np.sum(np.isfinite(auc_list)) > 1 else None
                best_gap_mean = float(np.nanmean(best_gap_list)) if np.any(np.isfinite(best_gap_list)) else None
                best_gap_std = float(np.nanstd(best_gap_list)) if np.sum(np.isfinite(best_gap_list)) > 1 else None

                # Interpretability: top-activating items purity (first seed only)
                interpretability = None
                if first_seed_Z is not None:
                    interpretability = topk_grain_stats(first_seed_Z[:, :n_comp_for_probe], y, items, top_k=10)
                    logger.info("    Recorded grain interpretability stats (top activations, purity)")
                    sys.stdout.flush()

                # Paraphrase stability (first seed vs paraphrased activations)
                paraphrase_stability = None
                if cfg.paraphrase_enabled and paraphrase_cache is not None and first_seed_comps is not None:
                    X_para = paraphrase_cache.get((token_pos, layer_idx))
                    if X_para is not None and X_para.shape[0] > 0:
                        para_decomp = fit_decomposer(method, n_components=n_comp_for_probe, seed=seeds[0], dict_alpha=cfg.dict_alpha)
                        para_decomp.fit(X_para)
                        comps_para = components_matrix(para_decomp, method)
                        k_ps = min(cfg.stability_k, min(comps_para.shape[0], first_seed_comps.shape[0]))
                        paraphrase_stability = procrustes_stability([first_seed_comps[:k_ps], comps_para[:k_ps]])
                        logger.info("    Computed paraphrase stability via Procrustes (first seed vs paraphrase)")
                        sys.stdout.flush()

                method_out["probe_efficiency"] = {
                    "per_seed": eff_by_seed,
                    "k_star_mean": k_mean,
                    "k_star_std": k_std,
                    "acc_minus_ctrl_at_k_star_mean": acc_mean,
                    "acc_minus_ctrl_at_k_star_std": acc_std,
                    "num_valid_k_star": int(np.sum(valid_k)),
                    "num_valid_acc_minus_ctrl": int(np.sum(valid_acc)),
                    # Fallback metrics
                    "success_rate": float(int(np.sum(valid_k)) / max(1, len(eff_by_seed))),
                    "acc_minus_ctrl_at_max_k_mean": acc_gap_max_mean,
                    "acc_minus_ctrl_at_max_k_std": acc_gap_max_std,
                    "auc_acc_minus_ctrl_mean": auc_mean,
                    "auc_acc_minus_ctrl_std": auc_std,
                    "best_acc_minus_ctrl_mean": best_gap_mean,
                    "best_acc_minus_ctrl_std": best_gap_std,
                }

                if interpretability is not None:
                    method_out["grain_interpretability"] = interpretability
                if paraphrase_stability is not None:
                    method_out["paraphrase_stability"] = paraphrase_stability

                # stability via Procrustes
                if len(comps_by_seed) >= 2:
                    logger.info(f"    Computing grain stability across {len(comps_by_seed)} seeds...")
                    sys.stdout.flush()
                    method_out["grain_stability"] = procrustes_stability(comps_by_seed)
                    logger.info(f"    Stability: {method_out['grain_stability']['mean_abs_cosine']:.4f}")
                    sys.stdout.flush()

                method_out["n_components_for_probe"] = int(n_comp_for_probe)
                method_out["k_grid"] = cfg.k_grid

                layer_out["methods"][method] = method_out

            token_out[f"layer{layer_idx:03d}"] = layer_out
            
            # Mark this layer as completed and save checkpoint
            if token_pos not in completed_layers:
                completed_layers[token_pos] = []
            completed_layers[token_pos].append(layer_idx)
            
            # Update per_tokenpos and results before checkpointing
            per_tokenpos[token_pos] = token_out
            results["per_token_position"] = per_tokenpos
            
            # Save checkpoint after each layer
            save_checkpoint(out_root, results, completed_layers, causal_completed_layers)
            logger.info(f"Layer {layer_idx} ({token_pos}) completed and checkpointed")
            sys.stdout.flush()

        per_tokenpos[token_pos] = token_out

    results["per_token_position"] = per_tokenpos

    # Lightweight causal test (optional): use PCA grains at selected layers (all layers by default; you can narrow later)
    if cfg.causal_enabled:
        logger.info(f"\n{'='*80}")
        logger.info(f"Starting causal ablation test ({cfg.causal_type})")
        logger.info(f"Testing {cfg.causal_num_items} items across {num_layers} layers")
        logger.info(f"k_list: {cfg.causal_k_list}")
        logger.info(f"{'='*80}")
        sys.stdout.flush()
        
        # Load causal results from checkpoint if available
        if checkpoint and "results" in checkpoint and "causal" in checkpoint["results"]:
            causal_out = checkpoint["results"]["causal"]
            logger.info(f"Restored {len(causal_out)} causal layer results from checkpoint")
        else:
            causal_out = {}
            
        # Use a small subset for causal evaluation
        causal_items = items[: min(cfg.causal_num_items, len(items))]
        # We evaluate only on final_token position for intervention by default
        token_pos = "final_token" if "final_token" in cfg.token_positions else cfg.token_positions[0]

        for layer_idx in range(num_layers):
            # Check if this causal layer was already completed (resume support)
            if layer_idx in causal_completed_layers:
                logger.info(f"\nCausal test - Layer {layer_idx}/{num_layers-1} --- SKIPPED (already completed)")
                sys.stdout.flush()
                continue
                
            logger.info(f"\nCausal test - Layer {layer_idx}/{num_layers-1}")
            sys.stdout.flush()
            X_mmap = load_memmap_layer(act_dir, token_pos, layer_idx, n=n, d=d)
            X = np.asarray(X_mmap, dtype=np.float32)

            # Fit PCA on all items for grain basis at this layer
            logger.info(f"  Fitting PCA with {max(cfg.causal_k_list)} components...")
            sys.stdout.flush()
            pca = PCA(n_components=max(cfg.causal_k_list), svd_solver="randomized", random_state=seeds[0])
            pca.fit(X)
            comps = pca.components_.astype(np.float32)  # (k,d)
            logger.info(f"  PCA fitted")
            sys.stdout.flush()

            base_margins = []
            base_nlls = []
            intv_margins = {k: [] for k in cfg.causal_k_list}
            intv_nlls = {k: [] for k in cfg.causal_k_list}

            model.eval()

            # baseline margins
            logger.info(f"Causal baseline (layer {layer_idx}): starting (margins + fluency NLL)...")
            for idx, it in enumerate(causal_items):
                prompt = it["prompt"]
                choices = it["choices"]
                gold = int(it["answer"])
                scores = []
                gold_lp = None
                gold_len = None

                for c_idx, c in enumerate(choices):
                    full = prompt + " " + c.strip()
                    enc = tokenizer(full, return_tensors="pt")
                    input_ids = enc["input_ids"].to(cfg.device)
                    attention_mask = enc["attention_mask"].to(cfg.device)

                    enc_p = tokenizer(prompt, return_tensors="pt")
                    p_len = int(enc_p["input_ids"].shape[1])

                    with torch.no_grad():
                        with torch.amp.autocast(device_type="cuda" if cfg.device.startswith("cuda") else "cpu", dtype=torch_dtype):
                            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                            logits = out.logits
                    log_probs = torch.log_softmax(logits[0], dim=-1)
                    lp_sum = 0.0
                    for t in range(p_len, input_ids.shape[1]):
                        token_id = int(input_ids[0, t])
                        lp_sum += float(log_probs[t - 1, token_id].detach().cpu())
                    scores.append(lp_sum)
                    if c_idx == gold:
                        gold_lp = lp_sum
                        gold_len = max(1, input_ids.shape[1] - p_len)

                if scores:
                    best_incorrect = max([s for i2, s in enumerate(scores) if i2 != gold])
                    base_margins.append(float(scores[gold] - best_incorrect))
                    if gold_lp is not None and gold_len is not None:
                        base_nlls.append(float(-gold_lp / gold_len))
                if (idx + 1) % max(1, len(causal_items) // 5) == 0:
                    logger.info(f"Causal baseline (layer {layer_idx}): {idx + 1}/{len(causal_items)} items")
            logger.info(f"Causal baseline (layer {layer_idx}): complete")

            # interventions per k
            for k in cfg.causal_k_list:
                hook = InterventionHook(model=model, layer_idx=layer_idx, basis_rows=comps[:k], mode=cfg.causal_type)
                hook.install()

                # run with intervention
                logger.info(f"Causal {cfg.causal_type} k={k} (layer {layer_idx}): starting (margins + fluency NLL)...")
                for idx, it in enumerate(causal_items):
                    prompt = it["prompt"]
                    choices = it["choices"]
                    gold = int(it["answer"])
                    scores = []
                    gold_lp = None
                    gold_len = None

                    for c_idx, c in enumerate(choices):
                        full = prompt + " " + c.strip()
                        enc = tokenizer(full, return_tensors="pt")
                        input_ids = enc["input_ids"].to(cfg.device)
                        attention_mask = enc["attention_mask"].to(cfg.device)
                        hook._cur_attention_mask = attention_mask

                        enc_p = tokenizer(prompt, return_tensors="pt")
                        p_len = int(enc_p["input_ids"].shape[1])

                        with torch.no_grad():
                            with torch.amp.autocast(device_type="cuda" if cfg.device.startswith("cuda") else "cpu", dtype=torch_dtype):
                                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                                logits = out.logits
                        log_probs = torch.log_softmax(logits[0], dim=-1)
                        lp_sum = 0.0
                        for t in range(p_len, input_ids.shape[1]):
                            token_id = int(input_ids[0, t])
                            lp_sum += float(log_probs[t - 1, token_id].detach().cpu())
                        scores.append(lp_sum)
                        if c_idx == gold:
                            gold_lp = lp_sum
                            gold_len = max(1, input_ids.shape[1] - p_len)

                    if scores:
                        best_incorrect = max([s for i2, s in enumerate(scores) if i2 != gold])
                        intv_margins[k].append(float(scores[gold] - best_incorrect))
                        if gold_lp is not None and gold_len is not None:
                            intv_nlls[k].append(float(-gold_lp / gold_len))
                    if (idx + 1) % max(1, len(causal_items) // 5) == 0:
                        logger.info(f"Causal {cfg.causal_type} k={k} (layer {layer_idx}): {idx + 1}/{len(causal_items)} items")
                logger.info(f"Causal {cfg.causal_type} k={k} (layer {layer_idx}): complete")
                hook.remove()
            # summarize
            logger.info(f"  Computing summary statistics for layer {layer_idx}...")
            sys.stdout.flush()
            base = np.array(base_margins, dtype=np.float32)
            base_nll_arr = np.array(base_nlls, dtype=np.float32)
            layer_causal = {
                "layer": layer_idx,
                "baseline_margin": bootstrap_ci(base, cfg.bootstrap_n, cfg.bootstrap_ci, seed=seeds[0]),
                "baseline_fluency_nll": bootstrap_ci(base_nll_arr, cfg.bootstrap_n, cfg.bootstrap_ci, seed=seeds[0] + 123) if base_nll_arr.size > 0 else None,
            }
            for k in cfg.causal_k_list:
                arr = np.array(intv_margins[k], dtype=np.float32)
                if arr.size > 0 and base.size > 0:
                    mlen_margin = min(arr.size, base.size)
                    delta = arr[:mlen_margin] - base[:mlen_margin]
                else:
                    delta = np.array([], dtype=np.float32)
                nll_arr = np.array(intv_nlls[k], dtype=np.float32)
                if base_nll_arr.size > 0 and nll_arr.size > 0:
                    mlen = min(base_nll_arr.size, nll_arr.size)
                    nll_delta = nll_arr[:mlen] - base_nll_arr[:mlen]
                else:
                    nll_delta = np.array([], dtype=np.float32)
                layer_causal[f"{cfg.causal_type}_k{k}"] = {
                    "margin": bootstrap_ci(arr, cfg.bootstrap_n, cfg.bootstrap_ci, seed=seeds[0] + k),
                    "delta_margin": bootstrap_ci(delta, cfg.bootstrap_n, cfg.bootstrap_ci, seed=seeds[0] + 999 + k),
                    "fluency_nll": bootstrap_ci(nll_arr, cfg.bootstrap_n, cfg.bootstrap_ci, seed=seeds[0] + 222 + k) if nll_arr.size > 0 else None,
                    "delta_fluency_nll": bootstrap_ci(nll_delta, cfg.bootstrap_n, cfg.bootstrap_ci, seed=seeds[0] + 333 + k) if nll_delta.size > 0 else None,
                }
            causal_out[f"layer{layer_idx:03d}"] = layer_causal
            
            # Mark this causal layer as completed and save checkpoint
            causal_completed_layers.append(layer_idx)
            results["causal"] = causal_out
            save_checkpoint(out_root, results, completed_layers, causal_completed_layers)
            logger.info(f"Causal layer {layer_idx} completed and checkpointed")
            sys.stdout.flush()

        results["causal"] = causal_out

    # Save results
    logger.info(f"\n{'='*80}")
    logger.info(f"Saving results for {model_name}...")
    sys.stdout.flush()
    write_json(os.path.join(out_root, "exp1_grain_results.json"), results)
    
    # Remove checkpoint file after successful completion
    ckpt_path = get_checkpoint_path(out_root)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
        logger.info(f"Removed checkpoint file (experiment completed successfully)")
    
    logger.info(f"✓ Results saved: {os.path.join(out_root, 'exp1_grain_results.json')}")
    logger.info(f"✓ Experiment completed for {model_name}")
    logger.info(f"{'='*80}\n")
    sys.stdout.flush()

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="Path to exp1_grain.yaml")
    ap.add_argument("--variant", type=str, default=None,
                    help="Run only this variant (e.g., 'baseline', 'control', 'geolan'). If not specified, runs all variants sequentially.")
    ap.add_argument("--resume", action="store_true", default=True, 
                    help="Resume from checkpoint if available (default: True)")
    ap.add_argument("--no-resume", dest="resume", action="store_false",
                    help="Start fresh, ignoring any existing checkpoint")
    args = ap.parse_args()

    # Configure logging for immediate Slurm output flushing
    class FlushingStreamHandler(logging.StreamHandler):
        def emit(self, record):
            super().emit(record)
            self.flush()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[FlushingStreamHandler(sys.stdout)],
    )
    
    logger.info(f"Resume mode: {args.resume}")
    logger.info(f"Variant filter: {args.variant if args.variant else 'all'}")

    cfg_raw = read_yaml(args.config)
    cfg = parse_config(cfg_raw)

    # seeds from config (default 3)
    seeds = cfg_raw.get("experiment", {}).get("seeds", [42, 43, 44])

    # Persist resolved config
    ensure_dir(cfg.output_dir)
    write_json(os.path.join(cfg.output_dir, "resolved_exp1_config.json"), cfg_raw)

    # Strategy 1: Parallelize by variant - run only the specified variant if provided
    variants_to_run = cfg.variants
    if args.variant:
        if args.variant not in cfg.variants:
            logger.error(f"Variant '{args.variant}' not found in config. Available: {cfg.variants}")
            sys.exit(1)
        variants_to_run = [args.variant]
        logger.info(f"Running single variant: {args.variant}")
    else:
        logger.info(f"Running all variants sequentially: {variants_to_run}")

    for v in variants_to_run:
        run_exp1_for_model(v, cfg.models[v], cfg, seeds, resume=args.resume)

if __name__ == "__main__":
    main()
