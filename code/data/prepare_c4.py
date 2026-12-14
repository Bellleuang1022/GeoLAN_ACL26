# src/data/prepare_c4.py
import argparse
import logging
import json
import math
import os
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer   
    import torch
except Exception:
    torch = None


@dataclass
class PrepConfig:
    dataset: str
    name: Optional[str]
    split: str
    streaming: bool
    shuffle: bool
    shuffle_buffer: int
    seed: int
    num_shards: int
    shard_index: int
    tokenizer: str
    seq_len: int
    doc_separator: str  # "eos" or "none"
    out_dir: str
    shard_size_seqs: int
    max_docs: Optional[int]
    max_tokens: Optional[int]
    state_path: Optional[str]
    save_state_every_seqs: int
    device: str
    require_gpu: bool
    cuda_device: int


def write_parquet(rows: List[Dict[str, List[int]]], out_path: Path) -> None:
    """
    rows: [{"input_ids":[...], "attention_mask":[...]}, ...]
    """
    if not rows:
        return

    # Use int32 for token ids; int8 for masks to keep parquet compact.
    input_ids = pa.array([r["input_ids"] for r in rows], type=pa.list_(pa.int32()))
    attn = pa.array([r["attention_mask"] for r in rows], type=pa.list_(pa.int8()))
    table = pa.table({"input_ids": input_ids, "attention_mask": attn})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_path, compression="zstd")


def save_state(ds, state_path: Path) -> None:
    state = ds.state_dict()  # resumable iterator state :contentReference[oaicite:6]{index=6}
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with open(state_path, "wb") as f:
        pickle.dump(state, f)


def load_state(ds, state_path: Path):
    with open(state_path, "rb") as f:
        state = pickle.load(f)
    ds.load_state_dict(state)  # :contentReference[oaicite:7]{index=7}
    return ds


def iter_text(ds) -> Iterable[str]:
    for ex in ds:
        t = ex.get("text", "")
        if not isinstance(t, str):
            continue
        t = t.strip()
        if t:
            yield t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, required=True,
                    help="HF dataset name, e.g. allenai/c4 or stas/c4-en-10k")
    ap.add_argument("--name", type=str, default=None,
                    help="HF dataset config name, e.g. en for allenai/c4")
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--streaming", action="store_true")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--shuffle_buffer", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--num_shards", type=int, default=1,
                    help="Shard the *input stream* into N pieces (for parallel jobs). :contentReference[oaicite:8]{index=8}")
    ap.add_argument("--shard_index", type=int, default=0,
                    help="Which shard to process [0..num_shards-1].")

    ap.add_argument("--tokenizer", type=str, required=True,
                    help="Tokenizer name/path (e.g., meta-llama/Llama-2-7b-hf or your local tokenizer dir).")
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--doc_separator", type=str, default="eos", choices=["eos", "none"])

    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--shard_size_seqs", type=int, default=10_000,
                    help="How many packed sequences per output parquet shard.")
    ap.add_argument("--max_docs", type=int, default=None,
                    help="Stop after N documents (useful for SMALL-C4).")
    ap.add_argument("--max_tokens", type=int, default=None,
                    help="Stop after approximately N tokens *emitted* into packed sequences.")

    ap.add_argument("--state_path", type=str, default=None,
                    help="Optional pickle path for streaming resume state. :contentReference[oaicite:9]{index=9}")
    ap.add_argument("--save_state_every_seqs", type=int, default=50_000)
    ap.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG","INFO","WARNING","ERROR","CRITICAL"],
                    help="Logging level.")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"],
                    help="Computation device preference (note: tokenization runs on CPU; this sets up Torch context for downstream GPU use).")
    ap.add_argument("--require_gpu", action="store_true",
                    help="If set, fail when CUDA is not available.")
    ap.add_argument("--cuda_device", type=int, default=0,
                    help="CUDA device index to use when `--device=cuda`.")

    args = ap.parse_args()
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logger = logging.getLogger("prepare_c4")
    # Torch / device setup
    if args.device == "auto":
        chosen_device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    else:
        chosen_device = args.device
    if chosen_device == "cuda":
        if torch is None or not torch.cuda.is_available():
            msg = "CUDA requested but torch or CUDA is not available"
            logger.error(msg)
            if args.require_gpu:
                raise RuntimeError(msg)
            logger.warning("Falling back to CPU")
            chosen_device = "cpu"
        else:
            # Select device and log info
            try:
                num_devices = torch.cuda.device_count()
                if not (0 <= args.cuda_device < num_devices):
                    logger.warning("Requested cuda_device=%d out of range [0,%d); defaulting to 0", args.cuda_device, num_devices)
                    args.cuda_device = 0
                torch.cuda.set_device(args.cuda_device)
                name = torch.cuda.get_device_name(args.cuda_device)
                cap = torch.cuda.get_device_capability(args.cuda_device)
                logger.info("Using CUDA device %d: %s (capability %s)", args.cuda_device, name, cap)
                torch.backends.cudnn.benchmark = True
            except Exception as e:
                logger.warning("Failed to fully initialize CUDA: %s; continuing", e)
    else:
        logger.info("Using CPU device")
    cfg = PrepConfig(
        dataset=args.dataset,
        name=args.name,
        split=args.split,
        streaming=args.streaming,
        shuffle=args.shuffle,
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        tokenizer=args.tokenizer,
        seq_len=args.seq_len,
        doc_separator=args.doc_separator,
        out_dir=args.out_dir,
        shard_size_seqs=args.shard_size_seqs,
        max_docs=args.max_docs,
        max_tokens=args.max_tokens,
        state_path=args.state_path,
        save_state_every_seqs=args.save_state_every_seqs,
        device=chosen_device,
        require_gpu=args.require_gpu,
        cuda_device=args.cuda_device,
    )

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save config for reproducibility.
    with open(out_dir/f"prep_config_{cfg.seed}.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)
    logger.info("Saved config to %s", out_dir/f"prep_config_{cfg.seed}.json")

    # Load dataset (streaming is recommended for huge corpora). :contentReference[oaicite:10]{index=10}
    logger.info("Loading dataset %s (name=%s, split=%s, streaming=%s)", cfg.dataset, cfg.name, cfg.split, cfg.streaming)
    ds = load_dataset(cfg.dataset, cfg.name, split=cfg.split, streaming=cfg.streaming)

    # Shuffle first (important: take/skip lock shard order; shuffling should happen before such ops). :contentReference[oaicite:11]{index=11}
    if cfg.shuffle:
        ds = ds.shuffle(buffer_size=cfg.shuffle_buffer, seed=cfg.seed)
        logger.info("Shuffling dataset with buffer=%d, seed=%d", cfg.shuffle_buffer, cfg.seed)

    # Shard input stream for parallel preprocessing. :contentReference[oaicite:12]{index=12}
    if cfg.num_shards > 1:
        if not (0 <= cfg.shard_index < cfg.num_shards):
            raise ValueError("--shard_index must be in [0, num_shards).")
        ds = ds.shard(num_shards=cfg.num_shards, index=cfg.shard_index)
        logger.info("Processing input shard %d/%d", cfg.shard_index, cfg.num_shards)

    # Resume (streaming only).
    # Ensure state path includes seed in filename for reproducibility across runs.
    seeded_state_path: Optional[Path] = None
    if cfg.state_path:
        sp = Path(cfg.state_path)
        if sp.is_dir():
            seeded_state_path = sp / f"state_{cfg.shard_index:03d}_{cfg.seed}.pkl"
        else:
            # Insert seed before suffix if possible, else append.
            stem = sp.stem
            suffix = sp.suffix or ".pkl"
            parent = sp.parent
            seeded_state_path = parent / f"{stem}_{cfg.shard_index:03d}_{cfg.seed}{suffix}"
    if cfg.streaming and seeded_state_path and seeded_state_path.exists():
        ds = load_state(ds, seeded_state_path)
        logger.info("Loaded resume state from %s", seeded_state_path)

    logger.info("Loading tokenizer %s", cfg.tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer, use_fast=True)  # :contentReference[oaicite:13]{index=13}
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define eos_token_id (needed for doc separation).")

    eos_id = tokenizer.eos_token_id

    # Packing buffer
    buffer: List[int] = []
    rows: List[Dict[str, List[int]]] = []

    seq_count = 0
    doc_count = 0
    token_emitted = 0
    shard_id = 0

    def flush_shard():
        nonlocal rows, shard_id
        if not rows:
            return
        shard_path = out_dir / "parquet" / f"shard_{cfg.shard_index:03d}_{shard_id:06d}_{cfg.seed}.parquet"
        write_parquet(rows, shard_path)
        rows = []
        shard_id += 1

    # Iterate documents
    pbar = tqdm(total=None, desc="Packing sequences", dynamic_ncols=True)
    logger.info("Begin packing with seq_len=%d, shard_size_seqs=%d, doc_separator=%s", cfg.seq_len, cfg.shard_size_seqs, cfg.doc_separator)
    for text in iter_text(ds):
        doc_count += 1
        if cfg.max_docs is not None and doc_count > cfg.max_docs:
            break

        # Tokenize one document
        ids = tokenizer(text, add_special_tokens=False, return_attention_mask=False)["input_ids"]

        if cfg.doc_separator == "eos":
            ids = ids + [eos_id]

        # Append to buffer
        buffer.extend(ids)

        # Emit fixed-length sequences from buffer
        while len(buffer) >= cfg.seq_len:
            seq = buffer[: cfg.seq_len]
            buffer = buffer[cfg.seq_len :]

            rows.append({
                "input_ids": seq,
                "attention_mask": [1] * cfg.seq_len,
            })
            seq_count += 1
            token_emitted += cfg.seq_len

            pbar.update(1)
            pbar.set_postfix({
                "seqs": seq_count,
                "docs": doc_count,
                "tokens_out": token_emitted,
                "shards_written": shard_id,
            })

            # Write shard if big enough
            if len(rows) >= cfg.shard_size_seqs:
                flush_shard()
                logger.info("Flushed shard %d with %d sequences", shard_id-1, cfg.shard_size_seqs)

            # Save state periodically (streaming only)
            if cfg.streaming and seeded_state_path and (seq_count % cfg.save_state_every_seqs == 0):
                save_state(ds, seeded_state_path)
                logger.debug("Saved resume state to %s at seq_count=%d", seeded_state_path, seq_count)

            # Stop after token budget
            if cfg.max_tokens is not None and token_emitted >= cfg.max_tokens:
                break

        if cfg.max_tokens is not None and token_emitted >= cfg.max_tokens:
            break

    pbar.close()
    flush_shard()

    # Final state save
    if cfg.streaming and seeded_state_path:
        save_state(ds, seeded_state_path)
        logger.info("Saved final resume state to %s", seeded_state_path)

    # Write summary
    summary = {
        "docs_processed": doc_count,
        "seqs_written": seq_count,
        "tokens_emitted": token_emitted,
        "seq_len": cfg.seq_len,
        "num_input_shards": cfg.num_shards,
        "input_shard_index": cfg.shard_index,
    }
    summary_path = out_dir / f"prep_summary_shard_{cfg.shard_index:03d}_{cfg.seed}.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Wrote summary to %s", summary_path)
    logger.info("Done: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
