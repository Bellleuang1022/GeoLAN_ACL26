# src/data/inspect_packed.py
import argparse
from pathlib import Path

import pyarrow.parquet as pq
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet_dir", type=str, required=True)
    ap.add_argument("--max_files", type=int, default=50)
    args = ap.parse_args()

    pdir = Path(args.parquet_dir)
    files = sorted(pdir.glob("*.parquet"))[: args.max_files]
    if not files:
        raise SystemExit(f"No parquet files found in {pdir}")

    total_rows = 0
    min_len = 10**18
    max_len = 0

    for fp in tqdm(files, desc="Inspecting"):
        table = pq.read_table(fp, columns=["input_ids"])
        col = table["input_ids"]
        # list length per row
        lens = [len(x.as_py()) for x in col]
        total_rows += len(lens)
        min_len = min(min_len, min(lens))
        max_len = max(max_len, max(lens))

    print(f"Files checked: {len(files)}")
    print(f"Rows checked : {total_rows}")
    print(f"Min seq len : {min_len}")
    print(f"Max seq len : {max_len}")


if __name__ == "__main__":
    main()
