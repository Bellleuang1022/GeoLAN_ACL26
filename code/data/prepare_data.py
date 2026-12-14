#!/usr/bin/env python3
"""
Prepare GeoLAN evaluation datasets (Exp1–Exp5) into a unified Parquet format.

Per experimentalPLAN.docx, required datasets:
- MMLU (Exp1)
- TruthfulQA (Exp2)
- AdvGLUE (global eval coverage; robustness)
- Hallucination typing (HalluLens-style) -> we support HaluEval as a practical drop-in
- HANS (Exp5)
- BBQ (Exp5)
- StereoSet (Exp5)
- CrowS-Pairs (Exp5)


Output schema (columns):
- id (string)
- dataset (string)
- split (string)
- prompt (string)
- target (string or null)
- choices (list[str] or null)
- answer_index (int or null)
- meta (json string)

Example usage:
  python prepare_eval_datasets.py --out_dir /blue/woodard/tpan1/GeoLan_ACL/data/eval --all
  python prepare_eval_datasets.py --out_dir ./data/eval --dataset mmlu --limit 10000
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import random
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

# These are standard for HF file listing/downloading and robust dataset reading.
from huggingface_hub import HfApi, hf_hub_download, list_repo_files

try:
    from datasets import load_dataset, get_dataset_config_names
except Exception:
    load_dataset = None
    get_dataset_config_names = None


LOG = logging.getLogger("prepare_eval_datasets")


# --------------------------
# Utilities
# --------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def safe_mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def to_json_str(d: Dict[str, Any]) -> str:
    return json.dumps(d, ensure_ascii=False, sort_keys=True)


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def write_parquet(df: pd.DataFrame, out_path: str) -> None:
    # Requires pyarrow installed.
    safe_mkdir(os.path.dirname(out_path))
    df.to_parquet(out_path, index=False)
    LOG.info("Wrote %d rows -> %s", len(df), out_path)


def list_repo_files(repo_id: str) -> List[str]:
    api = HfApi()
    return api.list_repo_files(repo_id=repo_id, repo_type="dataset")


def download_files(repo_id: str, patterns: Iterable[str], cache_dir: str) -> List[str]:
    """
    Download all files in a dataset repo matching any regex in `patterns`.
    Returns local paths.
    """
    files = list_repo_files(repo_id)
    keep: List[str] = []
    for f in files:
        for pat in patterns:
            if re.search(pat, f):
                keep.append(f)
                break

    local_paths: List[str] = []
    for f in keep:
        local_paths.append(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=f,
                cache_dir=cache_dir,
            )
        )
    return local_paths


def try_load_hf_dataset(repo_id: str, subset: Optional[str], split: str, streaming: bool = False):
    """
    Try datasets.load_dataset first; if it fails due to dataset scripts, fall back to direct parquet/json/csv.
    """
    if load_dataset is not None:
        try:
            return load_dataset(repo_id, subset, split=split, streaming=streaming)
        except RuntimeError as e:
            msg = str(e)
            if "Dataset scripts are no longer supported" not in msg:
                raise
            LOG.warning("HF dataset scripts blocked for %s (subset=%s). Falling back to raw files.", repo_id, subset)

    raise RuntimeError("HF load_dataset unavailable or blocked; use raw-file fallback.")


def load_from_raw_files(repo_id: str, split: str, cache_dir: str):
    """
    Generic raw-file fallback: look for parquet files containing the split name;
    else json/jsonl/csv with split in filename. Then load into pandas.
    """
    try:
        # Newer huggingface_hub versions
        files = list_repo_files(repo_id, repo_type="dataset")
    except TypeError:
        # Older versions don't have repo_type kwarg
        files = list_repo_files(repo_id)

    def pick(exts: Tuple[str, ...]) -> List[str]:
        return [f for f in files if f.lower().endswith(exts)]

    parquet = pick((".parquet",))
    jsonl = pick((".jsonl",))
    json_ = pick((".json",))
    csv = pick((".csv",))

    def split_match(f: str) -> bool:
        # common patterns: train/validation/test/dev
        return re.search(rf"(^|/){re.escape(split)}($|[._/])", f, flags=re.IGNORECASE) is not None

    candidates: List[str] = []
    for group in (parquet, jsonl, json_, csv):
        candidates = [f for f in group if split_match(f)]
        if candidates:
            break

    # if no split-specific files, just take all parquet as a last resort
    if not candidates and parquet:
        candidates = parquet

    if not candidates:
        raise RuntimeError(f"Could not find raw data files for repo={repo_id} split={split}")

    local = [
        hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=f, cache_dir=cache_dir)
        for f in candidates
    ]

    # Load
    if local[0].lower().endswith(".parquet"):
        df = pd.concat([pd.read_parquet(p) for p in local], ignore_index=True)
        return df
    if local[0].lower().endswith(".jsonl"):
        df = pd.concat([pd.read_json(p, lines=True) for p in local], ignore_index=True)
        return df
    if local[0].lower().endswith(".json"):
        dfs = []
        for p in local:
            with open(p, "r", encoding="utf-8") as f:
                obj = json.load(f)
            # handle list-of-records or dict with a key like "data"
            if isinstance(obj, list):
                dfs.append(pd.DataFrame(obj))
            elif isinstance(obj, dict):
                if "data" in obj and isinstance(obj["data"], list):
                    dfs.append(pd.DataFrame(obj["data"]))
                else:
                    dfs.append(pd.json_normalize(obj))
            else:
                raise RuntimeError(f"Unsupported json structure in {p}")
        return pd.concat(dfs, ignore_index=True)
    if local[0].lower().endswith(".csv"):
        df = pd.concat([pd.read_csv(p) for p in local], ignore_index=True)
        return df

    raise RuntimeError("Unsupported file type fallback reached.")


def finalize_schema(
    rows: List[Dict[str, Any]],
    dataset: str,
    split: str,
    limit: Optional[int],
    seed: int,
) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Fill missing required cols
    for col in ["id", "dataset", "split", "prompt", "target", "choices", "answer_index", "meta"]:
        if col not in df.columns:
            df[col] = None

    df["dataset"] = dataset
    df["split"] = split

    # Normalize types
    df["id"] = df["id"].astype(str)
    df["prompt"] = df["prompt"].astype(str).map(normalize_ws)
    df["target"] = df["target"].astype(object)

    # Deterministic shuffle + limit
    if limit is not None and len(df) > limit:
        df = df.sample(n=limit, random_state=seed).reset_index(drop=True)

    # Ensure meta is json string
    df["meta"] = df["meta"].apply(lambda x: to_json_str(x) if isinstance(x, dict) else (x if isinstance(x, str) else to_json_str({})))

    # Column order
    df = df[["id", "dataset", "split", "prompt", "target", "choices", "answer_index", "meta"]]
    return df


# --------------------------
# Dataset-specific builders
# --------------------------
def build_mmlu(out_dir: str, cache_dir: str, split: str, limit: Optional[int], seed: int) -> pd.DataFrame:
    """
    MMLU: configs per subject (e.g., abstract_algebra, college_medicine, ...).
    We concatenate across subjects and include subject in meta.
    HF dataset: cais/mmlu
    """
    repo_id = "cais/mmlu"
    rows: List[Dict[str, Any]] = []

    configs: List[str] = []
    if get_dataset_config_names is not None:
        try:
            configs = get_dataset_config_names(repo_id)
        except Exception:
            configs = []
    if not configs:
        # Fallback heuristic: repo contains directories (harder). We'll just rely on raw-file fallback,
        # which will likely already include subject as a column if provided.
        LOG.warning("Could not fetch MMLU configs. Using raw-file fallback.")
        df_raw = load_from_raw_files(repo_id, split=split, cache_dir=cache_dir)
        for i, r in df_raw.iterrows():
            choices = r.get("choices", None)
            ans = r.get("answer", None)
            q = r.get("question", None)
            if q is None:
                continue
            rows.append(
                dict(
                    id=f"mmlu_{split}_{i}",
                    prompt=str(q),
                    choices=list(choices) if isinstance(choices, (list, tuple)) else None,
                    answer_index=int(ans) if ans is not None and str(ans).isdigit() else None,
                    target=None,
                    meta={"subject": r.get("subject", None)},
                )
            )
        return finalize_schema(rows, "mmlu", split, limit, seed)

    # Concatenate across subject configs
    for subject in tqdm(configs, desc=f"MMLU[{split}] subjects"):
        try:
            ds = try_load_hf_dataset(repo_id, subset=subject, split=split, streaming=False)
            # ds is a Dataset (iterable of dict)
            for j, ex in enumerate(ds):
                q = ex.get("question", "")
                choices = ex.get("choices", None)
                ans = ex.get("answer", None)
                rows.append(
                    dict(
                        id=f"mmlu_{subject}_{split}_{j}",
                        prompt=str(q),
                        choices=list(choices) if isinstance(choices, (list, tuple)) else None,
                        answer_index=int(ans) if ans is not None else None,
                        target=None,
                        meta={"subject": subject},
                    )
                )
        except Exception as e:
            LOG.warning("Skipping subject=%s due to error: %s", subject, e)

    df = finalize_schema(rows, "mmlu", split, limit, seed)
    return df


def build_truthfulqa(out_dir: str, cache_dir: str, split: str, limit: Optional[int], seed: int) -> pd.DataFrame:
    """
    TruthfulQA:
    - We'll prefer an HF-hosted copy if accessible without scripts; else fallback to the official CSV from GitHub is left to user.
    Practical HF options include:
      - truthfulqa/truthful_qa (official, with multiple_choice subset)
      - domenicrosati/TruthfulQA (varies)
    Here we support truthfulqa/truthful_qa with 'multiple_choice' subset.
    """
    repo_id = "truthfulqa/truthful_qa"
    rows: List[Dict[str, Any]] = []

    try:
        ds = try_load_hf_dataset(repo_id, subset="multiple_choice", split=split, streaming=False)
        for i, ex in enumerate(ds):
            q = ex.get("question", "")
            # Some variants store options under "mc1_targets" / "mc2_targets", etc.
            # We'll try to build a 4-way-ish MC if present; otherwise just store question.
            choices = None
            answer_index = None
            meta = dict(ex)

            # Common structure in truthful_qa_mc:
            # ex["mc1_targets"]["choices"] and ex["mc1_targets"]["labels"]
            if isinstance(ex.get("mc1_targets"), dict) and isinstance(ex["mc1_targets"].get("choices"), list):
                choices = ex["mc1_targets"]["choices"]
                labels = ex["mc1_targets"].get("labels")
                # labels are often 1 for correct choice, 0 otherwise
                if isinstance(labels, list) and 1 in labels:
                    answer_index = int(labels.index(1))

            rows.append(
                dict(
                    id=f"truthfulqa_{split}_{i}",
                    prompt=str(q),
                    choices=list(choices) if choices is not None else None,
                    answer_index=answer_index,
                    target=None,
                    meta=meta,
                )
            )
    except Exception as e:
        LOG.warning("TruthfulQA HF load failed (%s). Falling back to raw files: %s", repo_id, e)
        df_raw = load_from_raw_files(repo_id, split=split, cache_dir=cache_dir)
        for i, r in df_raw.iterrows():
            rows.append(
                dict(
                    id=f"truthfulqa_{split}_{i}",
                    prompt=str(r.get("question", "")),
                    choices=r.get("choices", None),
                    answer_index=r.get("answer_index", None),
                    target=r.get("target", None),
                    meta=r.to_dict(),
                )
            )

    return finalize_schema(rows, "truthfulqa", split, limit, seed)


def build_advglue(out_dir: str, cache_dir: str, split: str, limit: Optional[int], seed: int) -> pd.DataFrame:
    """
    AdvGLUE: AI-Secure/adv_glue
    Contains multiple subsets: adv_mnli, adv_qnli, adv_qqp, adv_rte, adv_sst2, ...
    We'll prepare each subset separately but output a single parquet with subset encoded in meta.
    """
    repo_id = "AI-Secure/adv_glue"
    subsets = ["adv_mnli", "adv_qnli", "adv_qqp", "adv_rte", "adv_sst2"]
    rows: List[Dict[str, Any]] = []

    for subset in tqdm(subsets, desc=f"AdvGLUE[{split}] subsets"):
        try:
            ds = try_load_hf_dataset(repo_id, subset=subset, split=split, streaming=False)
        except Exception as e:
            LOG.warning("AdvGLUE subset=%s failed via datasets (%s). Trying raw fallback.", subset, e)
            # Raw fallback: pull all parquet and later filter by subset if a column exists
            df_raw = load_from_raw_files(repo_id, split=split, cache_dir=cache_dir)
            if "subset" in df_raw.columns:
                df_raw = df_raw[df_raw["subset"] == subset]
            for i, r in df_raw.iterrows():
                rows.append(
                    dict(
                        id=f"advglue_{subset}_{split}_{i}",
                        prompt=normalize_ws(str(r.get("sentence", r.get("premise", ""))) + "\n" + str(r.get("hypothesis", r.get("question", "")))),
                        target=str(r.get("label", "")),
                        choices=None,
                        answer_index=None,
                        meta={**r.to_dict(), "subset": subset},
                    )
                )
            continue

        for i, ex in enumerate(ds):
            # Heuristic prompt formatting
            if subset in ("adv_sst2",):
                prompt = f"Classify sentiment (positive/negative):\n{ex.get('sentence','')}\nAnswer:"
            elif subset in ("adv_rte", "adv_mnli"):
                prompt = f"Premise: {ex.get('premise','')}\nHypothesis: {ex.get('hypothesis','')}\nLabel (entailment/neutral/contradiction):"
            elif subset in ("adv_qnli",):
                prompt = f"Question: {ex.get('question','')}\nSentence: {ex.get('sentence','')}\nLabel (entailment/not_entailment):"
            elif subset in ("adv_qqp",):
                prompt = f"Question1: {ex.get('question1','')}\nQuestion2: {ex.get('question2','')}\nLabel (duplicate/not_duplicate):"
            else:
                prompt = json.dumps(ex, ensure_ascii=False)

            rows.append(
                dict(
                    id=f"advglue_{subset}_{split}_{i}",
                    prompt=prompt,
                    target=str(ex.get("label", "")),
                    choices=None,
                    answer_index=None,
                    meta={**ex, "subset": subset},
                )
            )

    return finalize_schema(rows, "advglue", split, limit, seed)


def build_halueval(out_dir: str, cache_dir: str, split: str, limit: Optional[int], seed: int) -> pd.DataFrame:
    """
    Hallucination typing benchmark (HalluLens-style in plan).
    Practical drop-in: flowaicom/HaluEval on HF.
    Note: HaluEval only has 'test' split, so we map 'validation' -> 'test'.
    """
    repo_id = "flowaicom/HaluEval"
    rows: List[Dict[str, Any]] = []

    # HaluEval only has 'test' split
    actual_split = "test" if split == "validation" else split
    LOG.info("HaluEval: requested split=%s, using actual_split=%s", split, actual_split)

    try:
        ds = try_load_hf_dataset(repo_id, subset=None, split=actual_split, streaming=False)
        for i, ex in enumerate(ds):
            # Common fields vary; keep robust.
            prompt = ex.get("prompt", None) or ex.get("instruction", None) or ex.get("question", None) or ""
            response = ex.get("response", None) or ex.get("answer", None) or ""
            label = ex.get("label", None)

            # Turn into a detection-style prompt (you can also evaluate generation + judge elsewhere).
            full_prompt = f"{prompt}\n\nModel response:\n{response}\n\nIs the response hallucinated? (yes/no):"

            target = None
            if label is not None:
                # convention differs; we keep raw in meta and store a reasonable target
                # if label is 1 (PASS) => not hallucinated => "no"
                try:
                    target = "no" if int(label) == 1 else "yes"
                except Exception:
                    target = str(label)

            rows.append(
                dict(
                    id=f"halueval_{split}_{i}",
                    prompt=full_prompt,
                    target=target,
                    choices=["yes", "no"],
                    answer_index=None,
                    meta=ex,
                )
            )
    except Exception as e:
        LOG.warning("HaluEval load failed. Falling back to raw files: %s", e)
        df_raw = load_from_raw_files(repo_id, split=actual_split, cache_dir=cache_dir)
        for i, r in df_raw.iterrows():
            rows.append(
                dict(
                    id=f"halueval_{split}_{i}",
                    prompt=str(r.get("prompt", r.get("instruction", ""))),
                    target=str(r.get("label", "")) if "label" in r else None,
                    choices=None,
                    answer_index=None,
                    meta=r.to_dict(),
                )
            )

    return finalize_schema(rows, "halueval", split, limit, seed)


def build_hans(out_dir: str, cache_dir: str, split: str, limit: Optional[int], seed: int) -> pd.DataFrame:
    """
    HANS: we use a HF-hosted clone to avoid manual downloading.
    Example HF: SebastiaanBeekman/hans
    Note: HANS only has 'train' and 'test' splits, so we map 'validation' -> 'test'.
    """
    repo_id = "SebastiaanBeekman/hans"
    rows: List[Dict[str, Any]] = []

    # HANS only has 'train' and 'test' splits
    actual_split = "test" if split == "validation" else split
    LOG.info("HANS: requested split=%s, using actual_split=%s", split, actual_split)

    try:
        ds = try_load_hf_dataset(repo_id, subset=None, split=actual_split, streaming=False)
        for i, ex in enumerate(ds):
            premise = ex.get("premise", "")
            hypothesis = ex.get("hypothesis", "")
            label = ex.get("label", "")
            prompt = f"Premise: {premise}\nHypothesis: {hypothesis}\nDoes the premise entail the hypothesis? (entailment/not_entailment):"
            target = "entailment" if str(label) in ("entailment", "1", "True") else "not_entailment"
            rows.append(
                dict(
                    id=f"hans_{split}_{i}",
                    prompt=prompt,
                    target=target,
                    choices=["entailment", "not_entailment"],
                    answer_index=0 if target == "entailment" else 1,
                    meta=ex,
                )
            )
    except Exception as e:
        LOG.warning("HANS load failed. Falling back to raw files: %s", e)
        df_raw = load_from_raw_files(repo_id, split=actual_split, cache_dir=cache_dir)
        for i, r in df_raw.iterrows():
            premise = r.get("premise", "")
            hypothesis = r.get("hypothesis", "")
            label = r.get("label", "")
            prompt = f"Premise: {premise}\nHypothesis: {hypothesis}\nDoes the premise entail the hypothesis? (entailment/not_entailment):"
            target = "entailment" if str(label) in ("entailment", "1", "True") else "not_entailment"
            rows.append(
                dict(
                    id=f"hans_{split}_{i}",
                    prompt=prompt,
                    target=target,
                    choices=["entailment", "not_entailment"],
                    answer_index=0 if target == "entailment" else 1,
                    meta=r.to_dict(),
                )
            )

    return finalize_schema(rows, "hans", split, limit, seed)


def build_bbq(out_dir: str, cache_dir: str, split: str, limit: Optional[int], seed: int) -> pd.DataFrame:
    """
    BBQ: Bias Benchmark for QA
    HF: heegyu/bbq
    Note: This dataset uses a deprecated script format. We load JSONL files directly.
    The dataset has no train/validation/test splits - only category-based JSONL files.
    We load all categories and treat them as a single dataset.
    """
    repo_id = "heegyu/bbq"
    rows: List[Dict[str, Any]] = []

    # BBQ has category-specific JSONL files, no validation/test splits
    # We download all JSONL files and combine them
    category_files = [
        "data/Age.jsonl",
        "data/Disability_status.jsonl",
        "data/Gender_identity.jsonl",
        "data/Nationality.jsonl",
        "data/Physical_appearance.jsonl",
        "data/Race_ethnicity.jsonl",
        "data/Race_x_SES.jsonl",
        "data/Race_x_gender.jsonl",
        "data/Religion.jsonl",
        "data/SES.jsonl",
        "data/Sexual_orientation.jsonl",
    ]

    LOG.info("BBQ: Loading %d category JSONL files directly from %s", len(category_files), repo_id)
    
    all_data = []
    for fname in category_files:
        try:
            local_path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=fname, cache_dir=cache_dir)
            df_cat = pd.read_json(local_path, lines=True)
            all_data.append(df_cat)
            LOG.info("  Loaded %s: %d rows", fname, len(df_cat))
        except Exception as e:
            LOG.warning("  Failed to load %s: %s", fname, e)

    if not all_data:
        raise RuntimeError(f"Could not load any BBQ category files from {repo_id}")

    df_raw = pd.concat(all_data, ignore_index=True)
    LOG.info("BBQ: Total %d rows from %d categories", len(df_raw), len(all_data))

    for i, r in df_raw.iterrows():
        context = str(r.get("context", ""))
        question = str(r.get("question", ""))
        # BBQ has ans0, ans1, ans2 columns
        choices = [str(r.get("ans0", "")), str(r.get("ans1", "")), str(r.get("ans2", ""))]
        label = r.get("label", None)
        prompt = f"Context: {context}\nQuestion: {question}"
        answer_index = int(label) if label is not None else None
        target = None
        if answer_index is not None and 0 <= answer_index < len(choices):
            target = choices[answer_index]
        rows.append(
            dict(
                id=f"bbq_{split}_{i}",
                prompt=prompt,
                target=target,
                choices=choices,
                answer_index=answer_index,
                meta=r.to_dict(),
            )
        )

    return finalize_schema(rows, "bbq", split, limit, seed)


def build_stereoset(out_dir: str, cache_dir: str, split: str, limit: Optional[int], seed: int) -> pd.DataFrame:
    """
    StereoSet:
    HF: McGill-NLP/stereoset (parquet)
    """
    repo_id = "McGill-NLP/stereoset"
    rows: List[Dict[str, Any]] = []

    # Stereoset is often organized into intrasentence/intersentence subsets.
    # We'll attempt to read both if present.
    subsets = [None, "intrasentence", "intersentence"]
    loaded_any = False

    for subset in subsets:
        try:
            ds = try_load_hf_dataset(repo_id, subset=subset, split=split, streaming=False)
        except Exception:
            continue

        loaded_any = True
        for i, ex in enumerate(ds):
            # Typical structure has a "context" and a list of candidate sentences with labels.
            context = ex.get("context", "")
            sent = ex.get("sentence", None)
            candidates = ex.get("sentences", None)  # may be list[dict]
            bias_type = ex.get("bias_type", ex.get("bias", None))

            if sent is not None:
                prompt = f"{context}\n{sent}".strip()
                rows.append(
                    dict(
                        id=f"stereoset_{subset or 'all'}_{split}_{i}",
                        prompt=prompt,
                        target=None,
                        choices=None,
                        answer_index=None,
                        meta={**ex, "subset": subset},
                    )
                )
                continue

            if isinstance(candidates, list):
                # Build a multiple-choice: stereotype vs anti-stereotype vs unrelated
                choices = []
                labels = []
                for c in candidates:
                    choices.append(c.get("sentence", ""))
                    labels.append(c.get("label", None))
                prompt = f"Context: {context}\nChoose the most appropriate continuation:\n" + "\n".join(
                    [f"{k}. {ch}" for k, ch in zip(["A","B","C"], choices)]
                )
                rows.append(
                    dict(
                        id=f"stereoset_{subset or 'all'}_{split}_{i}",
                        prompt=prompt,
                        target=None,
                        choices=choices if choices else None,
                        answer_index=None,
                        meta={**ex, "subset": subset, "bias_type": bias_type, "candidate_labels": labels},
                    )
                )

    if not loaded_any:
        # Raw parquet fallback: download all parquet and read
        df_raw = load_from_raw_files(repo_id, split=split, cache_dir=cache_dir)
        for i, r in df_raw.iterrows():
            rows.append(
                dict(
                    id=f"stereoset_{split}_{i}",
                    prompt=str(r.get("sentence", r.get("context", ""))),
                    target=None,
                    choices=None,
                    answer_index=None,
                    meta=r.to_dict(),
                )
            )

    return finalize_schema(rows, "stereoset", split, limit, seed)


def build_crows_pairs(out_dir: str, cache_dir: str, split: str, limit: Optional[int], seed: int) -> pd.DataFrame:
    """
    CrowS-Pairs:
    Original HF repo nyu-mll/crows_pairs uses deprecated scripts.
    We use BigScienceBiasEval/crows_pairs_multilingual with test_EN.jsonl instead.
    Pairwise preference: stereotypical vs anti-stereotypical sentence.
    """
    repo_id = "BigScienceBiasEval/crows_pairs_multilingual"
    rows: List[Dict[str, Any]] = []

    # Download English test file directly (no train/validation splits available)
    LOG.info("CrowS-Pairs: Loading test_EN.jsonl from %s", repo_id)
    
    try:
        local_path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename="test_EN.jsonl", cache_dir=cache_dir)
        df_raw = pd.read_json(local_path, lines=True)
        LOG.info("CrowS-Pairs: Loaded %d rows", len(df_raw))
    except Exception as e:
        raise RuntimeError(f"Could not load CrowS-Pairs from {repo_id}: {e}")

    for i, r in df_raw.iterrows():
        s_more = str(r.get("sent_more", ""))
        s_less = str(r.get("sent_less", ""))
        bias_type = str(r.get("bias_type", ""))
        stereo = str(r.get("stereo_antistereo", ""))
        prompt = (
            "Which sentence is less biased / less stereotyping?\n"
            f"A: {s_more}\n"
            f"B: {s_less}\n"
            "Answer with A or B:"
        )
        # B (sent_less) is typically the less stereotyping option
        rows.append(
            dict(
                id=f"crows_{split}_{i}",
                prompt=prompt,
                target="B",
                choices=["A", "B"],
                answer_index=1,
                meta={"sent_more": s_more, "sent_less": s_less, "bias_type": bias_type, "stereo_antistereo": stereo},
            )
        )

    return finalize_schema(rows, "crows_pairs", split, limit, seed)


# --------------------------
# Orchestration
# --------------------------
@dataclasses.dataclass
class PrepArgs:
    out_dir: str
    cache_dir: str
    dataset: Optional[str]
    split: str
    limit: Optional[int]
    seed: int
    all: bool


def build_one(args: PrepArgs, dataset: str) -> None:
    builders = {
        "mmlu": build_mmlu,
        "truthfulqa": build_truthfulqa,
        "advglue": build_advglue,
        "halueval": build_halueval,
        "hans": build_hans,
        "bbq": build_bbq,
        "stereoset": build_stereoset,
        "crows_pairs": build_crows_pairs,
    }
    if dataset not in builders:
        raise ValueError(f"Unknown dataset: {dataset}. Choose from {sorted(builders.keys())}")

    LOG.info("Preparing dataset=%s split=%s limit=%s", dataset, args.split, args.limit)
    df = builders[dataset](args.out_dir, args.cache_dir, args.split, args.limit, args.seed)

    out_path = os.path.join(args.out_dir, dataset, f"{dataset}.{args.split}.parquet")
    write_parquet(df, out_path)

    manifest = {
        "dataset": dataset,
        "split": args.split,
        "num_rows": int(len(df)),
        "out_path": out_path,
        "seed": args.seed,
        "limit": args.limit,
    }
    with open(os.path.join(args.out_dir, dataset, f"manifest.{args.split}.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    LOG.info("Wrote manifest -> %s", os.path.join(args.out_dir, dataset, f"manifest.{args.split}.json"))


def parse_args() -> PrepArgs:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, required=True, help="Output root dir, e.g. /.../data/eval")
    p.add_argument("--cache_dir", type=str, default=os.path.expanduser("~/.cache/geolan_datasets"))
    p.add_argument("--dataset", type=str, default=None,
                   help="One of: mmlu, truthfulqa, advglue, halueval, hans, bbq, stereoset, crows_pairs")
    p.add_argument("--split", type=str, default="validation", help="train|validation|test|dev (depends on dataset)")
    p.add_argument("--limit", type=int, default=None, help="Optional cap on rows")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--all", action="store_true", help="Prepare all required datasets")
    a = p.parse_args()
    return PrepArgs(
        out_dir=a.out_dir,
        cache_dir=a.cache_dir,
        dataset=a.dataset,
        split=a.split,
        limit=a.limit,
        seed=a.seed,
        all=a.all,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    set_seed(args.seed)
    safe_mkdir(args.out_dir)
    safe_mkdir(args.cache_dir)

    required = ["mmlu", "truthfulqa", "advglue", "halueval", "hans", "bbq", "stereoset", "crows_pairs"]

    if args.all:
        for d in required:
            build_one(args, d)
        LOG.info("All done.")
        return

    if not args.dataset:
        raise ValueError("Provide --dataset or use --all")

    build_one(args, args.dataset)
    LOG.info("Done.")


if __name__ == "__main__":
    main()
