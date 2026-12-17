#!/usr/bin/env python3
"""Convert CAH/LAION text_emb .npy shards to PipeANN/OdinANN float bins."""

from __future__ import annotations

import argparse
import re
import struct
from pathlib import Path

import numpy as np


def shard_key(path: Path) -> int:
    match = re.search(r"text_emb_(\d+)\.npy$", path.name)
    if not match:
        raise ValueError(f"Bad shard name: {path}")
    return int(match.group(1))


def completed_vectors(path: Path, dim: int) -> int:
    if not path.exists() or path.stat().st_size < 8:
        return 0
    vec_bytes = dim * 4
    size = path.stat().st_size
    with path.open("rb") as f:
        npts, old_dim = struct.unpack("<II", f.read(8))
    if old_dim != dim:
        raise SystemExit(f"Existing file dim={old_dim}, expected {dim}: {path}")
    done = max(0, (size - 8) // vec_bytes)
    aligned = 8 + done * vec_bytes
    if size != aligned:
        print(f"Truncating partial vector tail: {path}: {size} -> {aligned}")
        with path.open("r+b") as f:
            f.truncate(aligned)
    done = min(done, npts)
    print(f"Resume check: {path} header=({npts}, {old_dim}) done={done}")
    return done


def ensure_header(path: Path, npts: int, dim: int, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if force and path.exists():
        path.unlink()
    if not path.exists() or path.stat().st_size == 0:
        with path.open("wb") as f:
            f.write(struct.pack("<II", npts, dim))


def write_rows(f, rows: np.ndarray, normalize: bool) -> None:
    arr = np.asarray(rows, dtype=np.float32)
    if normalize:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr = arr / norms
    f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes(order="C"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-dir", required=True)
    parser.add_argument("--out-data", required=True)
    parser.add_argument("--out-query", required=True)
    parser.add_argument("--out-build")
    parser.add_argument("--data-npts", type=int, default=200_000_000)
    parser.add_argument("--query-npts", type=int, default=10_000)
    parser.add_argument("--build-npts", type=int, default=100_000_000)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--batch-rows", type=int, default=65536)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    shard_dir = Path(args.shard_dir)
    shards = sorted(shard_dir.glob("text_emb_*.npy"), key=shard_key)
    if not shards:
        raise SystemExit(f"No text_emb_*.npy files found in {shard_dir}")

    out_data = Path(args.out_data)
    out_query = Path(args.out_query)
    out_build = Path(args.out_build) if args.out_build else None

    if args.force:
        for p in [out_data, out_query, out_build]:
            if p and p.exists():
                p.unlink()

    ensure_header(out_data, args.data_npts, args.dim, False)
    ensure_header(out_query, args.query_npts, args.dim, False)
    if out_build:
        ensure_header(out_build, args.build_npts, args.dim, False)

    data_done = completed_vectors(out_data, args.dim) if args.resume else 0
    query_done = completed_vectors(out_query, args.dim) if args.resume else 0
    build_done = completed_vectors(out_build, args.dim) if args.resume and out_build else 0

    expected_build_done = min(data_done, args.build_npts)
    if out_build and build_done != expected_build_done:
        raise SystemExit(
            f"Build/data resume mismatch: build_done={build_done}, expected {expected_build_done}. "
            f"Remove {out_build} or rerun with --force."
        )

    if data_done < args.data_npts:
        global_pos = data_done
    else:
        global_pos = args.data_npts + query_done

    total_needed = args.data_npts + args.query_npts
    if global_pos >= total_needed:
        print("Outputs are already complete.")
        return

    data_f = out_data.open("r+b")
    query_f = out_query.open("r+b")
    build_f = out_build.open("r+b") if out_build else None
    try:
        data_f.seek(8 + min(data_done, args.data_npts) * args.dim * 4)
        query_f.seek(8 + min(query_done, args.query_npts) * args.dim * 4)
        if build_f:
            build_f.seek(8 + build_done * args.dim * 4)

        seen = 0
        written_data = data_done
        written_query = query_done
        written_build = build_done

        for shard in shards:
            arr = np.load(shard, mmap_mode="r")
            if arr.ndim != 2 or arr.shape[1] != args.dim:
                raise SystemExit(f"Unexpected shard shape {arr.shape} in {shard}; expected (*, {args.dim})")

            shard_rows = arr.shape[0]
            shard_start = seen
            shard_end = seen + shard_rows
            seen = shard_end

            if shard_end <= global_pos:
                continue
            if global_pos >= total_needed:
                break

            local = max(0, global_pos - shard_start)
            while local < shard_rows and global_pos < total_needed:
                take = min(args.batch_rows, shard_rows - local, total_needed - global_pos)
                batch = arr[local : local + take]
                batch_start = global_pos
                batch_end = global_pos + take

                if batch_start < args.data_npts:
                    data_take = min(batch_end, args.data_npts) - batch_start
                    write_rows(data_f, batch[:data_take], args.normalize)
                    written_data += data_take

                    if build_f and batch_start < args.build_npts:
                        build_take = min(batch_start + data_take, args.build_npts) - batch_start
                        if build_take > 0:
                            write_rows(build_f, batch[:build_take], args.normalize)
                            written_build += build_take

                if batch_end > args.data_npts:
                    query_lo = max(args.data_npts, batch_start)
                    offset = query_lo - batch_start
                    query_take = batch_end - query_lo
                    write_rows(query_f, batch[offset : offset + query_take], args.normalize)
                    written_query += query_take

                global_pos = batch_end
                local += take

                print(
                    f"progress global={global_pos}/{total_needed} "
                    f"data={written_data}/{args.data_npts} "
                    f"query={written_query}/{args.query_npts} "
                    f"build={written_build}/{args.build_npts if out_build else 0}",
                    flush=True,
                )

        if written_data != args.data_npts or written_query != args.query_npts:
            raise SystemExit(
                f"Not enough rows: data={written_data}/{args.data_npts}, "
                f"query={written_query}/{args.query_npts}"
            )
        if out_build and written_build != args.build_npts:
            raise SystemExit(f"Build output incomplete: {written_build}/{args.build_npts}")
    finally:
        data_f.close()
        query_f.close()
        if build_f:
            build_f.close()

    print(out_data)
    print(out_query)
    if out_build:
        print(out_build)


if __name__ == "__main__":
    main()
