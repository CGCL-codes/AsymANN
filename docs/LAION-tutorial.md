# AsymANN LAION CAH100M-512D Reproduction Guide

This guide explains how to reproduce the AsymANN CAH100M-512D high-dimensional insertion experiment. It is written for an external evaluator who wants to set up the dataset, build the initial index, generate ground truth, and run the insertion/search benchmark on a single Linux server.

The commands below use placeholder paths. Please replace them with local paths on your machine. No multi-server data transfer is assumed.

## 1. Experiment Summary

The experiment evaluates online insertion into a 512-dimensional, large-scale embedding dataset derived from the LAION CAH text embeddings.

| Item | Value |
| --- | --- |
| Dataset name used in this guide | CAH100M-512D |
| Source | LAION CAH text embeddings |
| Vector type in original files | float16 |
| Vector type used by the benchmark | float32 |
| Dimension | 512 |
| Initial indexed vectors | 100,000,000 |
| Inserted vectors | 100,000,000 |
| Query vectors | 10,000 |
| Insert batch size | 10,000,000 |
| Number of insert batches | 10 |
| Initial index range | `[0, 100M)` |
| Insert range | `[100M, 200M)` |
| Query range | `[200M, 200M + 10K)` |

The main benchmark first loads a 100M-vector disk index, then inserts another 100M vectors in 10 batches. Each batch inserts 10M vectors. Search is evaluated against 10K held-out query vectors.

## 2. Dataset Source

Download the CAH text embedding shards from:

```text
https://deploy.laion.ai/8f83b608504d46bb81708ec86e912220/embeddings/text_emb/
```

Important details:

```text
File format: NumPy .npy
Original dtype: float16
Dimension: 512
Available shards: text_emb_0.npy ... text_emb_409.npy
Total available vectors: 407,314,954
Typical shard shape: (1,000,448, 512)
Typical shard size: about 977 MiB
```

This dataset should be reported as CAH100M-512D or LAION CAH text embeddings. It is not the SISAP LAION100M-768D dataset.

## 3. Hardware and Storage Requirements

The experiment is large. We recommend a server with:

```text
CPU: many-core x86 server
Memory: at least several hundred GB
SSD space: preferably more than 2 TB free
Compiler: GCC or Clang with C++17 support
Python: Python 3.8+
```

Approximate storage usage:

| Artifact | Approximate size |
| --- | ---: |
| Required downloaded `.npy` shards for 200M + 10K vectors | about 206 GiB |
| Converted 200M data file, float32 | about 409.6 GB |
| Converted 100M base file, float32 | about 204.8 GB |
| Query file, 10K x 512 float32 | about 20 MB |
| Initial 100M disk index | hundreds of GB |
| PQ-compressed vectors with 128 bytes/vector | about 12.8 GB |
| Tags for 100M vectors | about 400 MB |
| Prefix ground truth files | small, about a few MB total for top-10 |

The insertion benchmark may create temporary shadow and merge files next to the index. If storage is limited, keep the dataset, index, and temporary update files on a large SSD and move the original `.npy` shards to a slower disk after conversion and verification.

## 4. Paths Used in This Guide

Choose a project path and a dataset path:

```bash
export PROJECT_ROOT=/path/to/AsymANN
export DATA_ROOT=/path/to/CAH100M-512D
```

Then define derived paths:

```bash
export RAW_DIR="$DATA_ROOT/raw/text_emb"
export GT_ROOT="$DATA_ROOT/gnd"
export LOG_DIR="$DATA_ROOT/logs"
export INDEX_ROOT="$DATA_ROOT/indices_upd"

export DATA_BIN="$DATA_ROOT/cah200M_text.bin"
export BASE_BIN="$DATA_ROOT/cah100M_text_base.bin"
export QUERY_BIN="$DATA_ROOT/cah_query_10k.bin"

export INDEX_PREFIX="$INDEX_ROOT/100M"
export FULL_GT="$GT_ROOT/cah200M_q10000_top10000.bin"
export GT_PREFIX_DIR="$GT_ROOT/100M_100M_q10000_topk_10Mstep"

mkdir -p "$RAW_DIR" "$GT_ROOT" "$LOG_DIR" "$INDEX_ROOT"
```

The expected final layout is:

```text
$DATA_ROOT/
  raw/text_emb/
    text_emb_0.npy
    text_emb_1.npy
    ...
    text_emb_required.tsv
  cah200M_text.bin
  cah100M_text_base.bin
  cah_query_10k.bin
  indices_upd/
    100M_disk.index
    100M_disk.index.tags
    100M_pq_compressed.bin
    100M_pq_pivots.bin
  gnd/
    cah200M_q10000_top10000.bin
    100M_100M_q10000_topk_10Mstep/
      gt_0.bin
      gt_10000000.bin
      ...
      gt_100000000.bin
  logs/
```

## 5. Build the Project

First build the bundled `liburing`, then configure and compile AsymANN in release mode with the required feature flags:

```bash
cd "$PROJECT_ROOT/third_party/liburing"
./configure
make -j"$(nproc)"
cd "$PROJECT_ROOT"

export ADDITIONAL_DEFINITIONS="-DBG_IO_THREAD -DDELTA_PRUNING"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```

If your environment does not support `io_uring`, pass `-DUSE_AIO=ON` to CMake (see the root `README.md`). Make sure the following binaries are available after compilation:

```text
build/tests/build_disk_index
build/tests/test_insert_search
build/tests/utils/compute_groundtruth
```

## 6. Prepare the Python Environment

The dataset conversion and ground-truth post-processing scripts require Python and NumPy:

```bash
cd "$PROJECT_ROOT"
python3 -m venv .venv-cah100m
source .venv-cah100m/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy tqdm
```

If a shared Python environment is already available, it is also fine to use it as long as `numpy` is installed.

## 7. Download the Required CAH Shards

The repository provides a helper script that downloads exactly the shards required for the 200M active vectors plus 10K query vectors.

Run it inside a persistent terminal session such as `tmux` because this step can take a long time:

```bash
tmux new -s cah_download
```

Inside the `tmux` session:

```bash
cd "$PROJECT_ROOT"
source .venv-cah100m/bin/activate

ROOT="$DATA_ROOT" \
DATA_NPTS=200000000 \
QUERY_NPTS=10000 \
bash scripts/dp/download_cah_text_emb_shards.sh \
  |& tee "$LOG_DIR/download_cah_text_emb_shards.log"
```

Detach from `tmux` with `Ctrl-b d`. Reattach later with:

```bash
tmux attach -t cah_download
```

After the download finishes, verify the required shards:

```bash
python3 - <<'PY'
from pathlib import Path
import os

data_root = Path(os.environ["DATA_ROOT"])
req = data_root / "raw/text_emb/text_emb_required.tsv"
root = req.parent
bad = []

for line in req.read_text().splitlines():
    if not line.strip() or line.startswith("idx\t"):
        continue
    idx, name, size, rows, cum_rows, url = line.split("\t")
    p = root / name
    if not p.exists():
        bad.append((name, "missing", size))
    elif p.stat().st_size != int(size):
        bad.append((name, p.stat().st_size, size))

if bad:
    print("Incomplete files:")
    for item in bad[:20]:
        print(item)
    raise SystemExit(1)

print("All required shards are complete.")
PY
```

The script should print:

```text
All required shards are complete.
```

If a shard is incomplete, rerun the download script. The download script is intended to be resumable.

## 8. Convert the Dataset to Benchmark Binary Format

The downloaded `.npy` shards are float16. The benchmark uses a float32 binary format. Convert the first 200M vectors to `cah200M_text.bin`, the first 100M vectors to `cah100M_text_base.bin`, and the next 10K vectors after 200M to `cah_query_10k.bin`.

```bash
cd "$PROJECT_ROOT"
source .venv-cah100m/bin/activate

python scripts/dp/convert_cah_text_emb_to_bin.py \
  --shard-dir "$RAW_DIR" \
  --out-data "$DATA_BIN" \
  --out-build "$BASE_BIN" \
  --out-query "$QUERY_BIN" \
  --data-npts 200000000 \
  --build-npts 100000000 \
  --query-npts 10000 \
  --dim 512 \
  |& tee "$LOG_DIR/convert_cah_text_emb_to_bin.log"
```

Verify the generated binary headers:

```bash
python3 - <<'PY'
from pathlib import Path
import os
import struct

data_root = Path(os.environ["DATA_ROOT"])
expected = {
    "cah200M_text.bin": (200000000, 512),
    "cah100M_text_base.bin": (100000000, 512),
    "cah_query_10k.bin": (10000, 512),
}

for name, exp in expected.items():
    p = data_root / name
    with p.open("rb") as f:
        npts, dim = struct.unpack("<II", f.read(8))
    print(p, "npts=", npts, "dim=", dim, "size=", p.stat().st_size)
    assert (npts, dim) == exp, (name, (npts, dim), exp)

print("Converted binary files look valid.")
PY
```

Expected output:

```text
cah200M_text.bin       npts=200000000 dim=512
cah100M_text_base.bin  npts=100000000 dim=512
cah_query_10k.bin      npts=10000     dim=512
Converted binary files look valid.
```

## 9. Optional: Archive Raw Shards After Conversion

After verifying the converted `.bin` files, the raw `.npy` shards are no longer needed for running the benchmark. They can be moved to a large HDD or archived elsewhere.

Example:

```bash
du -sh "$RAW_DIR"
mkdir -p /path/to/large-hdd/CAH100M-512D-raw-backup
rsync -ah --info=progress2 "$RAW_DIR"/ /path/to/large-hdd/CAH100M-512D-raw-backup/
```

After confirming the backup:

```bash
du -sh /path/to/large-hdd/CAH100M-512D-raw-backup
```

Then remove the raw shards from the SSD if needed:

```bash
rm -rf "$RAW_DIR"
```

Do this only after the converted `.bin` files have been checked successfully.

## 10. Generate Ground Truth

Ground truth is required for recall reporting. The benchmark needs prefix ground truth files for the initial index and for each insertion step.

First compute full top-10000 ground truth over the active 200M-vector dataset:

```bash
cd "$PROJECT_ROOT"
mkdir -p "$GT_ROOT"

build/tests/utils/compute_groundtruth float \
  "$DATA_BIN" \
  "$QUERY_BIN" \
  10000 \
  "$FULL_GT" \
  |& tee "$LOG_DIR/compute_groundtruth_top10000.log"
```

This step can also be run inside `tmux`:

```bash
tmux new -s cah_gt
```

Then generate prefix top-10 truth sets from the full top-10000 file:

```bash
cd "$PROJECT_ROOT"
source .venv-cah100m/bin/activate

python scripts/dp/gen_prefix_truthsets_from_full.py \
  --full-gt "$FULL_GT" \
  --out-dir "$GT_PREFIX_DIR" \
  --base-npts 100000000 \
  --insert-npts 100000000 \
  --step 10000000 \
  --topk 10 \
  |& tee "$LOG_DIR/gen_prefix_truthsets_from_full.log"
```

The generated prefix files are:

```text
gt_0.bin
gt_10000000.bin
gt_20000000.bin
...
gt_100000000.bin
```

They correspond to:

| File | Active vectors covered by GT |
| --- | --- |
| `gt_0.bin` | `[0, 100M)` |
| `gt_10000000.bin` | `[0, 110M)` |
| `gt_20000000.bin` | `[0, 120M)` |
| ... | ... |
| `gt_100000000.bin` | `[0, 200M)` |

Verify the prefix files:

```bash
python3 - <<'PY'
from pathlib import Path
import os
import struct

gt_dir = Path(os.environ["GT_PREFIX_DIR"])
ok = True

for inserted in range(0, 100000001, 10000000):
    p = gt_dir / f"gt_{inserted}.bin"
    if not p.exists():
        print("MISSING", p)
        ok = False
        continue
    with p.open("rb") as f:
        nq, k = struct.unpack("<II", f.read(8))
    print(p.name, "nq=", nq, "k=", k, "size=", p.stat().st_size)
    if nq != 10000 or k != 10:
        ok = False

raise SystemExit(0 if ok else 1)
PY
```

Use a full top-10000 ground-truth file for prefix generation. A smaller full GT, for example top-1000, may not contain enough neighbors after filtering to earlier prefixes.

## 11. Build the Initial 100M Index

The initial index contains the first 100M vectors from `cah100M_text_base.bin`.

Recommended parameters:

| Parameter | Value |
| --- | ---: |
| `R` | 96 |
| `L` | 128 |
| `L_DISK` | 128 |
| `M` | 500 |
| PQ bytes per vector | 128 |
| Distance metric | L2 |

The disk build budget `B` should reserve enough space for 128-byte PQ vectors and the cached-node reservation used by the code:

```text
B = 0.25 + 100000000 * 128 / 1024^3 = 12.170929 GiB
```

Run the initial index build:

```bash
cd "$PROJECT_ROOT"

DATA_ROOT="$DATA_ROOT" \
INDEX_PREFIX="$INDEX_PREFIX" \
R=96 \
L=128 \
M=500 \
PQ_BYTES=128 \
B=12.170929 \
bash scripts/dp/prepare_cah100m_100m.sh \
  |& tee "$LOG_DIR/prepare_cah100m_100m.log"
```

This is a long-running step. Running it in `tmux` is recommended:

```bash
tmux new -s cah_build_index
```

After the build completes, finalize the update-index metadata and tags:

```bash
cd "$PROJECT_ROOT"

DATA_ROOT="$DATA_ROOT" \
INDEX_PREFIX="$INDEX_PREFIX" \
VECS_PER_STEP=10000000 \
bash scripts/dp/finalize_cah100m_100m.sh \
  |& tee "$LOG_DIR/finalize_cah100m_100m.log"
```

Check that the index files exist:

```bash
ls -lh \
  "$INDEX_PREFIX"_disk.index \
  "$INDEX_PREFIX"_disk.index.tags \
  "$INDEX_PREFIX"_pq_compressed.bin \
  "$INDEX_PREFIX"_pq_pivots.bin
```

The filenames should look like:

```text
100M_disk.index
100M_disk.index.tags
100M_pq_compressed.bin
100M_pq_pivots.bin
```

## 12. Run the Insertion/Search Benchmark

The benchmark inserts vectors from `[100M, 200M)` into the initial 100M-vector index. It uses 10M vectors per batch for 10 batches.

Run:

```bash
cd "$PROJECT_ROOT"
mkdir -p "$PROJECT_ROOT/data/cah100m-insert"

DATA_ROOT="$DATA_ROOT" \
DATA_BIN="$DATA_BIN" \
QUERY_BIN="$QUERY_BIN" \
INDEX_PREFIX="$INDEX_PREFIX" \
GT_PREFIX_DIR="$GT_PREFIX_DIR" \
TRUTHSET_L_OFFSET=0 \
BASE_NPTS=100000000 \
INSERT_NPTS=100000000 \
QUERY_NPTS=10000 \
DIM=512 \
R=96 \
L_DISK=128 \
VECS_PER_STEP=10000000 \
NUM_STEPS=10 \
INSERT_THREADS=32 \
SEARCH_THREADS=32 \
LSEARCH_LIST="50" \
bash scripts/test/insert_test_cah100m.sh \
  |& tee "$LOG_DIR/insert_test_cah100m.log"
```

The key benchmark parameters are:

| Parameter | Meaning |
| --- | --- |
| `BASE_NPTS=100000000` | Number of vectors already in the initial disk index |
| `INSERT_NPTS=100000000` | Total number of inserted vectors |
| `VECS_PER_STEP=10000000` | Insert batch size |
| `NUM_STEPS=10` | Number of insertion batches |
| `INSERT_THREADS=32` | Insert threads |
| `SEARCH_THREADS=32` | Search threads |
| `TRUTHSET_L_OFFSET=0` | Prefix GT offset for AsymANN/OdinANN-style GT files |
| `LSEARCH_LIST="50"` | Search list size used for reporting |

The benchmark should report:

```text
search QPS
mean latency
tail latency
recall@10
disk I/Os
insert time
insert throughput
memory usage
```

Recall is meaningful only if the prefix GT files were generated successfully.

## 13. How to Check a Completed Run

After the benchmark finishes, check:

```bash
ls -lh "$LOG_DIR"
ls -lh "$PROJECT_ROOT/data/cah100m-insert"
```

The main log is:

```text
$LOG_DIR/insert_test_cah100m.log
```

The benchmark may also write per-run output files under:

```text
$PROJECT_ROOT/data/cah100m-insert/
```

Inspect the log for:

```text
Recall@10
QPS
Mean Lat
Disk IOs
Insert
memory
```

If recall is zero or missing, first verify that `GT_PREFIX_DIR` points to the generated prefix GT directory and that all `gt_*.bin` files exist.

## 14. Common Issues

### Download stops before all shards complete

Rerun:

```bash
ROOT="$DATA_ROOT" \
DATA_NPTS=200000000 \
QUERY_NPTS=10000 \
bash scripts/dp/download_cah_text_emb_shards.sh
```

Then rerun the shard verification snippet in Section 7.

### Python cannot import NumPy

Activate the Python environment:

```bash
cd "$PROJECT_ROOT"
source .venv-cah100m/bin/activate
python -m pip install numpy tqdm
```

### Ground truth generation is too slow

The full top-10000 GT over 200M vectors is expensive. Run it in `tmux` and make sure the output path is on a filesystem with enough free space.

### Prefix GT files are missing

Regenerate them from the full top-10000 GT:

```bash
python scripts/dp/gen_prefix_truthsets_from_full.py \
  --full-gt "$FULL_GT" \
  --out-dir "$GT_PREFIX_DIR" \
  --base-npts 100000000 \
  --insert-npts 100000000 \
  --step 10000000 \
  --topk 10
```

### The benchmark runs but recall is invalid

Check that the benchmark uses:

```bash
GT_PREFIX_DIR="$DATA_ROOT/gnd/100M_100M_q10000_topk_10Mstep"
TRUTHSET_L_OFFSET=0
```

Also check that the prefix file naming is:

```text
gt_0.bin
gt_10000000.bin
...
gt_100000000.bin
```

### SSD space becomes insufficient

The largest files are the converted 200M float32 data file, the 100M base file, and the disk index. If space is tight:

1. Verify the converted `.bin` files.
2. Archive the raw `.npy` shards to a larger HDD.
3. Remove the raw shards from the SSD.
4. Keep the active `.bin` data, index files, and temporary insertion files on SSD.
