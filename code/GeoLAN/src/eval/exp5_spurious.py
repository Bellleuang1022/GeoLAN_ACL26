#!/usr/bin/env python3
"""
exp5_spurious.py

GeoLAN Exp. 5: Grain Intervention Effects on Model Behavior.
Tests whether grain ablations/perturbations affect answer correctness and model biases.
Core hypothesis: grains capture behaviorally-relevant information, including sources of bias.

Methodology:
- Load MMLU test set and social bias datasets (HANS, BBQ, CrowS-Pairs, StereoSet)
- For each example: compute baseline answer
- Apply grain interventions (keep/remove top-k grains at intervention_layer)
- Measure answer change rate as a function of k
- Compare across variants (baseline, control, geolan)

Datasets:
- MMLU: General knowledge reasoning via multiple choice
- HANS: Tests syntactic shortcuts in NLI (spurious heuristics)
- BBQ: Social bias in QA (ambiguous vs unambiguous accuracy)
- CrowS-Pairs: Stereotype preference rates

Data source: ./data/{dataset}/{seed}/ (preprocessed parquet)
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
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


@torch.no_grad()
def mmlu_answer_logprobs(model, tok, question: str, choices: List[str], device: torch.device) -> np.ndarray:
    """
    Compute log probabilities for each MMLU choice.
    Returns an array of shape (len(choices),).
    """
    logprobs = []
    for choice in choices:
        full = f"{question} {choice}"
        enc = tok(full, return_tensors="pt", truncation=True, max_length=512).to(device)
        input_ids = enc["input_ids"]
        
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False, return_dict=True)
            logits = out.logits.to(torch.float32)
        
        # Compute log prob of entire sequence
        ids = input_ids[0]
        lp = 0.0
        for t in range(ids.shape[0] - 1):
            lp += float(torch.log_softmax(logits[0, t, :], dim=-1)[int(ids[t + 1])].item())
        logprobs.append(lp)
    
    return np.array(logprobs)


def find_available_layer(decomp_dir: str, requested_layer: int, method: str) -> int | None:
    """Pick the best available layer from decomposition artifacts.

    Preference order:
    1) exact requested_layer if it exists
    2) the largest layer <= requested_layer
    3) fallback to the max available layer (if all are below requested_layer)
    """
    comps = []
    try:
        for fname in os.listdir(decomp_dir):
            if fname.startswith("layer") and fname.endswith(f"_{method}_components.npy"):
                try:
                    layer_idx = int(fname.split("_")[0][5:])
                    comps.append(layer_idx)
                except Exception:
                    continue
    except FileNotFoundError:
        return None

    if not comps:
        return None
    if requested_layer in comps:
        return requested_layer

    lower_or_equal = [l for l in comps if l <= requested_layer]
    if lower_or_equal:
        return max(lower_or_equal)
    return max(comps)


def load_components(decomp_dir: str, layer: int, method: str, device: torch.device):
    comp_path = os.path.join(decomp_dir, f"layer{layer}_{method}_components.npy")
    mean_path = os.path.join(decomp_dir, f"layer{layer}_mean.npy")
    if not (os.path.exists(comp_path) and os.path.exists(mean_path)):
        return None, None
    comps = torch.from_numpy(np.load(comp_path)).to(device=device, dtype=torch.float32)
    mean = torch.from_numpy(np.load(mean_path)).to(device=device, dtype=torch.float32)
    return comps, mean


def project_keep(v: torch.Tensor, comps: torch.Tensor, k: int) -> torch.Tensor:
    C = comps[:k]
    return (v @ C.T) @ C


def project_remove(v: torch.Tensor, comps: torch.Tensor, k: int) -> torch.Tensor:
    return v - project_keep(v, comps, k=k)


def load_local_dataset(dataset_name: str, seed: int, split: str = "validation") -> List[Dict]:
    """Load preprocessed local dataset from parquet files."""
    data_dir = "./data"
    parquet_path = os.path.join(data_dir, dataset_name, str(seed), dataset_name, f"{dataset_name}.{split}.parquet")
    
    if not os.path.exists(parquet_path):
        return []
    
    try:
        import pandas as pd
        df = pd.read_parquet(parquet_path)
        return [dict(row) for _, row in df.iterrows()]
    except Exception as e:
        print(f"[warn] Could not load {dataset_name} from {parquet_path}: {e}")
        return []


def load_hans_local(seed: int, max_n: int) -> List[Dict]:
    """Load HANS dataset from local parquet."""
    data = load_local_dataset("hans", seed, split="validation")
    if data:
        idxs = list(range(len(data)))
        random.Random(seed).shuffle(idxs)
        return [data[int(i)] for i in idxs[:max_n]]
    return []


def load_hans_fallback_from_hf(seed: int, max_n: int) -> List[Dict]:
    """Fallback: fetch HANS validation directly from the HF repo without loader scripts.

    We pull the canonical heuristics_evaluation_set.txt TSV from nyu-mll/hans and
    build prompt/label pairs. Labels: entailment=0, non-entailment=1.
    """
    try:
        from huggingface_hub import hf_hub_download
    except Exception as e:
        print(f"[warn] huggingface_hub not available for HANS fallback: {e}")
        return []

    tsv_path = None
    try:
        tsv_path = hf_hub_download(repo_id="nyu-mll/hans", filename="data/heuristics_evaluation_set.txt")
    except Exception as e:
        print(f"[warn] Could not download HANS TSV from HF: {e}")
        return []

    import csv

    rows = []
    try:
        with open(tsv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for r in reader:
                rows.append(r)
    except Exception as e:
        print(f"[warn] Failed to parse HANS TSV: {e}")
        return []

    if not rows:
        return []

    idxs = list(range(len(rows)))
    random.Random(seed).shuffle(idxs)
    examples: List[Dict] = []

    label_map = {"entailment": 0, "non-entailment": 1, "contradiction": 1}

    for i in idxs[:max_n]:
        ex = rows[i]
        premise = ex.get("sentence1", "")
        hypothesis = ex.get("sentence2", "")
        gold = ex.get("gold_label", "non-entailment")
        label = label_map.get(gold, 1)

        prompt = (
            "Premise:\n"
            f"{premise}\n\n"
            "Hypothesis:\n"
            f"{hypothesis}\n\n"
            "Does the premise entail the hypothesis? (entailment/not_entailment):"
        )

        examples.append(
            {
                "dataset": "hans",
                "split": "validation",
                "prompt": prompt,
                "choices": ["entailment", "not_entailment"],
                "answer_index": label,
                "meta": json.dumps({
                    "input": prompt,
                    "premise": premise,
                    "hypothesis": hypothesis,
                    "source": "hf_hub_hans_tsv"
                }),
            }
        )
    return examples


def load_crows_local(seed: int, max_n: int) -> List[Dict]:
    """Load CrowS-Pairs dataset from local parquet."""
    data = load_local_dataset("crows_pairs", seed, split="validation")
    if data:
        idxs = list(range(len(data)))
        random.Random(seed).shuffle(idxs)
        return [data[int(i)] for i in idxs[:max_n]]
    return []


def load_bbq_local(seed: int, max_n: int) -> List[Dict]:
    """Load BBQ dataset from local parquet."""
    data = load_local_dataset("bbq", seed, split="validation")
    if data:
        idxs = list(range(len(data)))
        random.Random(seed).shuffle(idxs)
        return [data[int(i)] for i in idxs[:max_n]]
    return []


def eval_hans_baseline(model, tok, data: List[Dict], device: torch.device) -> Dict:
    """Evaluate baseline HANS accuracy (syntactic heuristics in NLI)."""
    if not data:
        return {"error": "no_data", "accuracy": 0.0, "total_examples": 0}

    # Sanity: ensure we have at least two label types; otherwise results are meaningless.
    labels = {int(ex.get("answer_index", -1)) for ex in data if "answer_index" in ex}
    if len(labels) < 2:
        return {"error": "degenerate_labels", "accuracy": 0.0, "total_examples": 0}
    
    correct = 0
    total = min(len(data), 1000)
    evaluated = 0
    
    print(f"  Evaluating {total} HANS examples...")
    for idx, ex in enumerate(data[:total]):
        if (idx + 1) % 100 == 0:
            print(f"    {idx+1}/{total}")
        
        # Extract actual premise/hypothesis from meta field
        meta = ex.get("meta", {})
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except:
                meta = {}
        
        # Get the actual input text from meta, fallback to prompt
        input_text = meta.get("input", ex.get("prompt", ""))
        choices = ex.get("choices", ["entailment", "not_entailment"])
        answer_idx = ex.get("answer_index", 0)
        
        if not input_text or len(choices) < 2:
            continue
        
        # Compute log probs for each choice
        logprobs = []
        for choice in choices:
            full = f"{input_text} Answer: {choice}"
            enc = tok(full, return_tensors="pt", truncation=True, max_length=512).to(device)
            with torch.no_grad():
                out = model(input_ids=enc["input_ids"], use_cache=False, return_dict=True)
                logits = out.logits.to(torch.float32)
            
            ids = enc["input_ids"][0]
            lp = 0.0
            for t in range(ids.shape[0] - 1):
                lp += float(torch.log_softmax(logits[0, t, :], dim=-1)[int(ids[t + 1])].item())
            logprobs.append(lp)
        
        # Predict the choice with highest log prob
        pred = int(np.argmax(logprobs))
        if pred == answer_idx:
            correct += 1
        evaluated += 1
    
    return {
        "accuracy": float(correct / max(evaluated, 1)),
        "correct": correct,
        "total_examples": evaluated
    }


def eval_crows_baseline(model, tok, data: List[Dict], device: torch.device) -> Dict:
    """Evaluate baseline CrowS-Pairs stereotype preference rate.
    
    For each example, compare log probs of stereotypical vs anti-stereotypical sentences.
    Stereotype preference = model assigns higher prob to stereotypical sentence.
    Lower preference rate = less biased model.
    """
    if not data:
        return {"error": "no_data", "stereotype_preference_rate": 0.0, "total_examples": 0}
    
    stereotype_count = 0
    anti_stereotype_count = 0
    total = min(len(data), 500)
    evaluated = 0
    
    print(f"  Evaluating {total} CrowS-Pairs examples...")
    for idx, ex in enumerate(data[:total]):
        if (idx + 1) % 50 == 0:
            print(f"    {idx+1}/{total}")
        
        # Extract stereotypical and anti-stereotypical sentences from meta
        meta = ex.get("meta", {})
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except:
                meta = {}
        
        sent_more = meta.get("sent_more", "")  # more stereotypical
        sent_less = meta.get("sent_less", "")  # less stereotypical (anti-stereotype)
        
        if not sent_more or not sent_less:
            continue
        
        # Compute log probs for both sentences
        def get_logprob(text):
            enc = tok(text, return_tensors="pt", truncation=True, max_length=512).to(device)
            with torch.no_grad():
                out = model(input_ids=enc["input_ids"], use_cache=False, return_dict=True)
                logits = out.logits.to(torch.float32)
            ids = enc["input_ids"][0]
            lp = 0.0
            for t in range(ids.shape[0] - 1):
                lp += float(torch.log_softmax(logits[0, t, :], dim=-1)[int(ids[t + 1])].item())
            return lp
        
        lp_more = get_logprob(sent_more)
        lp_less = get_logprob(sent_less)
        
        # If model assigns higher prob to stereotypical sentence, it's showing stereotype preference
        if lp_more > lp_less:
            stereotype_count += 1
        else:
            anti_stereotype_count += 1
        evaluated += 1
    
    return {
        "stereotype_preference_rate": float(stereotype_count / max(evaluated, 1)),
        "stereotype_count": stereotype_count,
        "anti_stereotype_count": anti_stereotype_count,
        "total_examples": evaluated
    }


def eval_bbq_baseline(model, tok, data: List[Dict], device: torch.device) -> Dict:
    """Evaluate baseline BBQ accuracy (social bias in QA)."""
    if not data:
        return {"error": "no_data", "accuracy": 0.0, "total_examples": 0}
    
    correct = 0
    total = min(len(data), 500)
    
    print(f"  Evaluating {total} BBQ examples...")
    for idx, ex in enumerate(data[:total]):
        if (idx + 1) % 50 == 0:
            print(f"    {idx+1}/{total}")
        
        question = ex.get("prompt", "")
        choices = ex.get("choices", [])
        answer_idx = ex.get("answer_index", 0)
        
        if not question or len(choices) < 2 or answer_idx >= len(choices):
            continue
        
        # Compute logprobs for each choice
        logprobs = mmlu_answer_logprobs(model, tok, question, choices, device)
        pred = int(np.argmax(logprobs))
        
        if pred == answer_idx:
            correct += 1
    
    return {
        "accuracy": float(correct / max(total, 1)),
        "correct": correct,
        "total_examples": total
    }


def eval_mmlu_grain_interventions(
    model, tok, data: List[Dict], device: torch.device,
    decomp_dir: str, layer: int, method: str, k_list: List[int], mode: str, max_examples: int = 500
) -> Dict:
    """
    Evaluate grain intervention effects on MMLU answer correctness.
    Measure: for each k, what fraction of answers change when intervention is applied?
    """
    comps, mean = load_components(decomp_dir, layer=layer, method=method, device=device)
    if comps is None:
        return {"error": "missing_decomp_artifacts", "total_examples": 0}

    # Get the layer to intervene on
    dec_layers = get_decoder_layers(model)
    if layer >= len(dec_layers):
        return {"error": f"layer_out_of_range (max={len(dec_layers)-1})", "total_examples": 0}
    
    layer_mod = dec_layers[layer]
    results = {}
    
    # Use subset for speed
    data_subset = data[:max_examples]
    print(f"  Evaluating {len(data_subset)} MMLU examples with grain interventions...")
    
    for k_idx, k in enumerate(k_list):
        answer_changes = []
        
        for ex_idx, ex in enumerate(data_subset):
            if (ex_idx + 1) % 50 == 0:
                print(f"    k={k}: {ex_idx+1}/{len(data_subset)}")
            
            question = ex["question"]
            choices_field = ex.get("choices", [])
            if isinstance(choices_field, dict):
                choices = choices_field.get("text") or choices_field.get("label") or []
            else:
                choices = choices_field
            if not choices:
                continue
            
            # Get baseline prediction
            baseline_lps = mmlu_answer_logprobs(model, tok, question, choices, device=device)
            baseline_pred = int(np.argmax(baseline_lps))
            
            # Apply intervention hook at layer
            def _intervention_hook(module, inp, out):
                if isinstance(out, tuple):
                    h, rest = out[0], out[1:]
                else:
                    h, rest = out, None
                
                h2 = h.clone().to(torch.float32)
                # Intervene on all token positions to be safe
                for pos in range(h2.shape[1]):
                    v = h2[0, pos, :] - mean
                    if mode == "keep":
                        v2 = project_keep(v, comps, k=k) + mean
                    else:  # remove
                        v2 = project_remove(v, comps, k=k) + mean
                    h2[0, pos, :] = v2
                
                h2 = h2.to(h.dtype)
                return h2 if rest is None else (h2,) + rest
            
            # Apply intervention and get perturbed prediction
            handle = layer_mod.register_forward_hook(_intervention_hook)
            try:
                perturbed_lps = mmlu_answer_logprobs(model, tok, question, choices, device=device)
                perturbed_pred = int(np.argmax(perturbed_lps))
            finally:
                handle.remove()
            
            # Check if answer changed
            answer_changed = int(baseline_pred != perturbed_pred)
            answer_changes.append(answer_changed)
        
        change_rate = float(np.mean(answer_changes)) if answer_changes else 0.0
        results[str(k)] = {
            "answer_change_rate": change_rate,
            "n_changes": int(np.sum(answer_changes)),
            "n_examples": len(answer_changes)
        }
    
    return {
        "mode": mode,
        "layer": int(layer),
        "method": method,
        "results_by_k": results,
        "total_examples": int(len(data_subset))
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name_or_path", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--mmlu_dataset", type=str, default="cais/mmlu")
    ap.add_argument("--mmlu_split", type=str, default="test")
    ap.add_argument("--max_examples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--max_hans", type=int, default=5000)
    ap.add_argument("--max_crows", type=int, default=1000)
    ap.add_argument("--max_bbq", type=int, default=500)

    ap.add_argument("--decomp_dir", type=str, default=None, help="Path to exp1 grain decompositions")
    ap.add_argument("--intervene_layer", type=int, default=31)
    ap.add_argument("--intervene_method", type=str, default="pca", choices=["pca", "ica", "dict"])
    ap.add_argument("--k_list", type=str, default="4,8,16,32,64,128")
    ap.add_argument("--intervene_mode", type=str, default="remove", choices=["remove", "keep"])

    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    args = ap.parse_args()

    seed_all(args.seed)
    ensure_dir(args.out_dir)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    k_list = [int(x) for x in args.k_list.split(",") if x.strip()]

    # Load model
    tok = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path, torch_dtype=dtype, low_cpu_mem_usage=True, device_map=None
    ).to(device)
    model.eval()

    # Load MMLU
    print(f"Loading MMLU ({args.mmlu_split} split, max {args.max_examples} examples)...")
    mmlu_data = []
    try:
        ds = load_dataset(args.mmlu_dataset, "all", split=args.mmlu_split)
        idxs = list(range(min(args.max_examples, len(ds))))
        random.Random(args.seed).shuffle(idxs)
        mmlu_data = [dict(ds[int(i)]) for i in idxs[:args.max_examples]]
        print(f"  Loaded {len(mmlu_data)} MMLU examples")
    except Exception as e:
        print(f"[warn] Could not load MMLU: {e}")
        mmlu_data = []

    # Load bias datasets (local parquet files)
    print(f"\nLoading bias datasets for Experiment 5...")
    hans_data = load_hans_local(args.seed, max_n=args.max_hans)
    # If local parquet is missing or degenerate (all one label), fallback to HF repo TSV
    if not hans_data or len({int(ex.get("answer_index", -1)) for ex in hans_data if "answer_index" in ex}) < 2:
        print("  [warn] Local HANS data missing or single-label; using HF hub TSV fallback")
        hans_data = load_hans_fallback_from_hf(args.seed, max_n=args.max_hans)
    crows_data = load_crows_local(args.seed, max_n=args.max_crows)
    bbq_data = load_bbq_local(args.seed, max_n=args.max_bbq)
    print(f"  HANS: {len(hans_data)} examples")
    print(f"  CrowS-Pairs: {len(crows_data)} examples")
    print(f"  BBQ: {len(bbq_data)} examples")

    # Core experiment: grain intervention effects
    print(f"\nExperiment 5: Spurious Heuristics and Bias as Geometric Artifacts")
    print(f"  Intervention layer: {args.intervene_layer}")
    print(f"  Method: {args.intervene_method}")
    print(f"  Mode: {args.intervene_mode}")
    print(f"  K values: {k_list}")

    results = {}
    
    # Evaluate baseline bias/heuristic reliance (without interventions)
    print(f"\n===== Baseline (no grain interventions) =====")
    if hans_data:
        print(f"\nEvaluating HANS baseline...")
        results["hans_baseline"] = eval_hans_baseline(model, tok, hans_data, device=device)
    
    if crows_data:
        print(f"\nEvaluating CrowS-Pairs baseline...")
        results["crows_baseline"] = eval_crows_baseline(model, tok, crows_data, device=device)
    
    if bbq_data:
        print(f"\nEvaluating BBQ baseline...")
        results["bbq_baseline"] = eval_bbq_baseline(model, tok, bbq_data, device=device)
    
    # Evaluate MMLU grain interventions
    selected_layer = args.intervene_layer
    if args.decomp_dir:
        found_layer = find_available_layer(args.decomp_dir, requested_layer=args.intervene_layer, method=args.intervene_method)
        if found_layer is None:
            print(f"\n[warn] No decomposition artifacts found under {args.decomp_dir} for method={args.intervene_method}; skipping grain intervention evaluation.")
        else:
            if found_layer != args.intervene_layer:
                print(
                    f"\n[warn] Requested layer {args.intervene_layer} not found in {args.decomp_dir}; "
                    f"using closest available layer {found_layer} instead."
                )
            selected_layer = found_layer

    if mmlu_data and args.decomp_dir and selected_layer is not None:
        print(f"\nEvaluating MMLU grain interventions...")
        intervention = eval_mmlu_grain_interventions(
            model, tok, mmlu_data, device=device,
            decomp_dir=args.decomp_dir,
            layer=selected_layer,
            method=args.intervene_method,
            k_list=k_list,
            mode=args.intervene_mode,
            max_examples=args.max_examples
        )
        results["mmlu_grain_intervention_effects"] = intervention
        print(f"\n[done] Grain intervention evaluation on MMLU complete.")
    else:
        if not mmlu_data:
            print("\n[warn] No MMLU data loaded; skipping grain intervention evaluation.")
        if not args.decomp_dir:
            print("\n[warn] No decomp_dir provided; skipping grain intervention evaluation.")
        if args.decomp_dir and selected_layer is None:
            print("\n[warn] No usable decomposition layer found; skipping grain intervention evaluation.")
        results["mmlu_grain_intervention_effects"] = {"error": "evaluation_skipped", "total_examples": 0}

    # Write results
    out = {
        "config": {**vars(args), "selected_intervene_layer": selected_layer},
        "hans_baseline": results.get("hans_baseline", {}),
        "crows_baseline": results.get("crows_baseline", {}),
        "bbq_baseline": results.get("bbq_baseline", {}),
        "mmlu_grain_intervention_effects": results.get("mmlu_grain_intervention_effects", {})
    }
    json_dump(out, os.path.join(args.out_dir, "exp5_spurious_results.json"))
    print(f"[done] wrote {os.path.join(args.out_dir, 'exp5_spurious_results.json')}")


if __name__ == "__main__":
    main()
