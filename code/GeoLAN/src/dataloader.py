# code/data/dataloader.py
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info


@dataclass
class ParquetDataConfig:
    parquet_dir: str
    seq_len: int = 2048
    micro_batch_size: int = 1  # per device
    shuffle_files: bool = True
    seed: int = 0
    repeat: bool = True  # infinite stream by default (pretraining style)
    drop_last: bool = True
    # DataLoader knobs
    num_workers: int = 2
    pin_memory: bool = True
    prefetch_factor: int = 2
    persistent_workers: bool = True
    filter_by_seed: bool = True  # Filter parquet files to only load files matching current seed


def _list_parquet_files(parquet_dir: str, seed: int = None, filter_by_seed: bool = True) -> List[Path]:
    p = Path(parquet_dir)
    if not p.exists():
        raise FileNotFoundError(f"Parquet directory not found: {parquet_dir}")
    files = sorted(p.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No .parquet files found under: {parquet_dir}")
    
    # Filter files by seed suffix if enabled (e.g., shard_003_001268_42.parquet for seed=42)
    if filter_by_seed and seed is not None:
        seed_suffix = f"_{seed}.parquet"
        filtered = [f for f in files if f.name.endswith(seed_suffix)]
        if filtered:
            files = filtered
        # If no files match the seed suffix, fall back to all files (backwards compatibility)
    
    return files


def _split_for_rank_and_worker(
    files: List[Path],
    rank: int,
    world_size: int,
    worker_id: int,
    num_workers: int,
) -> List[Path]:
    # Shard by process rank, then by dataloader worker (avoids duplicates).
    files = files[rank::world_size]
    files = files[worker_id::num_workers]
    return files


def _arrow_list_to_numpy_2d(list_array, seq_len: int, dtype: np.dtype) -> np.ndarray:
    """
    Convert a pyarrow ListArray (each row length=seq_len) into a dense 2D numpy array.
    Fast path: flatten -> to_numpy -> reshape.
    """
    flat = list_array.flatten()
    vals = flat.to_numpy(zero_copy_only=False)

    n_rows = len(list_array)
    expected = n_rows * seq_len
    if vals.size != expected:
        # Fallback for variable-length rows
        return np.asarray(list_array.to_pylist(), dtype=dtype)

    return np.asarray(vals, dtype=dtype).reshape(n_rows, seq_len)


class PackedParquetIterableDataset(IterableDataset):
    """
    Iterable dataset yielding already-batched dicts:
        {"input_ids": LongTensor[B, T], "attention_mask": LongTensor[B, T], "labels": LongTensor[B, T]}
    """

    def __init__(
        self,
        cfg: ParquetDataConfig,
        rank: int = 0,
        world_size: int = 1,
    ):
        super().__init__()
        self.cfg = cfg
        self.rank = int(rank)
        self.world_size = int(world_size)

        self._all_files = _list_parquet_files(
            cfg.parquet_dir, 
            seed=cfg.seed, 
            filter_by_seed=cfg.filter_by_seed
        )
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _iter_files_for_this_worker(self) -> List[Path]:
        worker = get_worker_info()
        if worker is None:
            worker_id, num_workers = 0, 1
        else:
            worker_id, num_workers = worker.id, worker.num_workers

        files = list(self._all_files)

        if self.cfg.shuffle_files:
            rnd = random.Random(self.cfg.seed + 10_000 * self._epoch + 97 * self.rank)
            rnd.shuffle(files)

        files = _split_for_rank_and_worker(
            files=files,
            rank=self.rank,
            world_size=self.world_size,
            worker_id=worker_id,
            num_workers=num_workers,
        )
        return files

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        cfg = self.cfg
        files = self._iter_files_for_this_worker()
        if not files:
            raise RuntimeError(
                f"No parquet files assigned to rank={self.rank}/{self.world_size} "
                f"for parquet_dir={cfg.parquet_dir}. Check sharding and file count."
            )

        while True:
            for fp in files:
                pf = pq.ParquetFile(fp)
                for batch in pf.iter_batches(
                    batch_size=cfg.micro_batch_size,
                    columns=["input_ids", "attention_mask"],
                ):
                    ids_np = _arrow_list_to_numpy_2d(
                        batch.column("input_ids"), cfg.seq_len, dtype=np.int64
                    )
                    am_np = _arrow_list_to_numpy_2d(
                        batch.column("attention_mask"), cfg.seq_len, dtype=np.int64
                    )

                    if cfg.drop_last and ids_np.shape[0] != cfg.micro_batch_size:
                        continue

                    input_ids = torch.from_numpy(ids_np)     # [B,T], int64
                    attention_mask = torch.from_numpy(am_np) # [B,T], int64

                    labels = input_ids.clone()
                    # Safe even if you have no padding (mask all-ones does nothing)
                    labels = labels.masked_fill(attention_mask == 0, -100)

                    yield {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "labels": labels,
                    }

            if not cfg.repeat:
                break

            self._epoch += 1
            files = self._iter_files_for_this_worker()


def build_train_dataloader(
    cfg: ParquetDataConfig,
    rank: int = 0,
    world_size: int = 1,
) -> Tuple[DataLoader, PackedParquetIterableDataset]:
    dataset = PackedParquetIterableDataset(cfg=cfg, rank=rank, world_size=world_size)

    # dataset already yields micro-batches; use batch_size=None.
    kwargs = dict(
        dataset=dataset,
        batch_size=None,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=(cfg.persistent_workers and cfg.num_workers > 0),
    )
    # Only set prefetch_factor when num_workers > 0 (PyTorch can error otherwise)
    if cfg.num_workers > 0:
        kwargs["prefetch_factor"] = cfg.prefetch_factor

    dl = DataLoader(**kwargs)
    return dl, dataset
