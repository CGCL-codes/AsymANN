#!/usr/bin/env python3
"""Generate gt_<inserted>.bin files from a full top-k truthset.

The input truthset should contain enough nearest neighbors over the full
dataset, for example top-1000 over 1M points. For each prefix
[0, base_npts + inserted), this script keeps the first target_topk IDs that
fall inside the prefix and writes an ids-only truthset.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path


def read_ids_matrix(path: Path) -> tuple[list[tuple[int, ...]], int, int]:
    with path.open("rb") as f:
        header = f.read(8)
        if len(header) != 8:
            raise SystemExit(f"Bad truthset header: {path}")

        nq, k = struct.unpack("<II", header)
        ids_size = nq * k * 4
        ids_blob = f.read(ids_size)
        if len(ids_blob) != ids_size:
            raise SystemExit(f"Bad truthset size: {path}")

    row_bytes = k * 4
    row_fmt = f"<{k}I"
    rows = [
        struct.unpack_from(row_fmt, ids_blob, q * row_bytes)
        for q in range(nq)
    ]
    return rows, nq, k


def write_ids_only(path: Path, rows: list[list[int]], topk: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row_fmt = f"<{topk}I"

    with path.open("wb") as f:
        f.write(struct.pack("<II", len(rows), topk))
        for row in rows:
            f.write(struct.pack(row_fmt, *row))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-gt", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--base-npts", type=int, required=True)
    parser.add_argument("--insert-npts", type=int, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--topk", type=int, default=10)
    args = parser.parse_args()

    full_gt = Path(args.full_gt)
    out_dir = Path(args.out_dir)
    rows, nq, full_topk = read_ids_matrix(full_gt)
    print(f"Loaded {nq} queries with top-{full_topk} IDs from {full_gt}")

    for inserted in range(0, args.insert_npts + args.step, args.step):
        inserted = min(inserted, args.insert_npts)
        prefix_npts = args.base_npts + inserted
        selected: list[list[int]] = []

        for q, row in enumerate(rows):
            keep = [idx for idx in row if idx < prefix_npts]
            if len(keep) < args.topk:
                raise SystemExit(
                    f"Query {q} has only {len(keep)} neighbors in prefix {prefix_npts}; "
                    f"compute a larger full top-k truthset."
                )
            selected.append(keep[: args.topk])

        out = out_dir / f"gt_{inserted}.bin"
        write_ids_only(out, selected, args.topk)
        print(out)

        if inserted == args.insert_npts:
            break


if __name__ == "__main__":
    main()
