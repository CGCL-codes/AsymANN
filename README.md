<div align="center">

<img src="docs/assets/asymann_logo.svg" alt="AsymANN" width="420"/>

<p><strong>Enabling Fast Update and Search for Graph-based Vector Index with Asymmetric Topology Consistency</strong></p>

<p>
  <a href="https://www.usenix.org/conference/fast27"><img alt="USENIX FAST '27" src="https://img.shields.io/badge/USENIX-FAST%20'27-0B5ED7.svg"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-4E94CE.svg"></a>
  <img alt="C++" src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg">
  <img alt="I/O Engine" src="https://img.shields.io/badge/I%2FO%20Engine-io__uring%20%7C%20AIO-8A2BE2.svg">
  <img alt="Build" src="https://img.shields.io/badge/Build-CMake-3BA55D.svg">
</p>

<p>
  <a href="https://tianbing111.github.io/files/AsymANN_FAST27.pdf"><strong>📄 Paper (PDF)</strong></a> •
  <a href="#-installation--quick-start">Installation &amp; Quick Start</a> •
  <a href="#-datasets--index-preparation">Datasets</a> •
  <a href="#-running-experiments">Experiments</a> •
  <a href="#-crash-recovery-tests">Crash Recovery</a> •
  <a href="#-repository-layout">Repository Layout</a> •
</p>

</div>

---

**AsymANN** is a research system for **concurrent graph-based approximate nearest-neighbor (ANN) search and online updates on NVMe SSDs**, accepted to **USENIX FAST '27 (Fall Cycle)**.

Production deployments store billion-scale vector graph indexes on SSDs for cost efficiency, but existing buffered or direct-insertion schemes suffer severe search degradation due to heavy I/O contention. AsymANN observes that graph topology updates are **asymmetric** by nature: monolithic forward edges must be persisted immediately to keep newly inserted nodes reachable, whereas fine-grained reverse edges can be safely deferred. By treating **topology consistency as a schedulable resource rather than a hard synchronous barrier**, AsymANN achieves high-throughput concurrent updates without stalling front-end queries.

- **Asymmetric Topology Maintenance**: Forward edges are persisted to disk immediately, while reverse edges are buffered in a compact in-memory *WarmGraph* and flushed in consolidated batches, eliminating random write amplification that blocks concurrent search I/O.

<div align="center">
  <img src="docs/assets/asymann_atmp.svg" alt="AsymANN Asymmetric Topology Maintenance Protocol (ATMP) Animation" width="900"/>
  <br/>
  <sub><i>AsymANN Core Design (ATMP &amp; WarmSearch): monolithic forward edges are persisted immediately (Rule 1), fine-grained 4-byte reverse edges are coalesced in in-memory WarmBlocks (Rule 2) and flushed in consolidated SSD page writes (Rule 3), while WarmSearch accelerates concurrent queries with zero disk I/O pre-search.</i></sub>
</div>

## ✨ Highlights

- **Bounded search latency under concurrent updates**: P50 / P90 / P99 query latency remains around 1.4 / 2 / 3 ms on SIFT100M while 100M vectors are concurrently inserted.
- **High concurrent throughput**: Achieves 2.3× / 2.5× higher search throughput than DiskANN / OdinANN under concurrent insertion-and-search workloads, with near-linear insertion scaling from 6 to 32 threads.
- **Preserved search accuracy**: Matches baseline Recall@10 under the same search budget across SIFT100M, DEEP100M, LAION CAH100M-512D, and SIFT1B.
- **Modest memory footprint**: *WarmGraph* stores compact 4-byte reverse-edge IDs in memory, keeping peak RAM usage far below DiskANN's in-memory delta buffer.

---

## 🛠️ Installation & Quick Start

### 1. Install System Dependencies

On Ubuntu 22.04 or newer:

```bash
sudo apt update
sudo apt install -y \
  build-essential cmake clang-format \
  libaio-dev libboost-all-dev libjemalloc-dev libopenblas-dev \
  python3 python3-pip python3-venv curl bc
```

> **Note:** Intel MKL can be used in place of OpenBLAS; CMake only requires a BLAS implementation providing `cblas.h` and CBLAS libraries.

### 2. Build Bundled `liburing` and AsymANN

From the repository root:

```bash
# Step 1: Build bundled liburing
cd third_party/liburing
./configure
make -j"$(nproc)"
cd ../..

# Step 2: Configure and build AsymANN
export ADDITIONAL_DEFINITIONS="-DBG_IO_THREAD -DDELTA_PRUNING"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```

On a clean checkout, `bash build.sh` runs the equivalent build step after `liburing` is built.

> **Fallback for environments without `io_uring`:** If your kernel or container restricts `io_uring`, build with the Linux AIO backend instead (fully compatible, slightly lower I/O throughput):
>
> ```bash
> export ADDITIONAL_DEFINITIONS="-DBG_IO_THREAD -DDELTA_PRUNING"
> cmake -S . -B build-aio -DCMAKE_BUILD_TYPE=Release -DUSE_AIO=ON
> cmake --build build-aio -j"$(nproc)"
> ```

A successful build under `build/` produces the core executables used by the workflows below:

```text
build/tests/build_disk_index
build/tests/gen_tags
build/tests/search_disk_index
build/tests/test_insert_search
build/tests/overall_performance
build/tests/test_delete_merge
build/tests/utils/compute_groundtruth
```

### 3. Quick Smoke Test (Getting Started)

To verify that AsymANN compiles and runs correctly without downloading large datasets (completes in under 1 minute):

```bash
ctest --test-dir build --output-on-failure
```

This runs the built-in `delete_merge_warm` and `delete_merge_disk` tests (`build/tests/test_delete_merge`), which construct a synthetic on-disk graph index and validate both the WarmGraph and disk-backed update/merge paths.

---

## 🗄️ Datasets & Index Preparation

Datasets are not redistributed in this repository; users are responsible for complying with each dataset's respective license and terms of use.

### Binary Vector & Ground-Truth Format

AsymANN uses the standard DiskANN/OdinANN binary format:

```text
uint32 number_of_vectors
uint32 vector_dimension
number_of_vectors * vector_dimension values in row-major order
```

Value types are selected on the command line as `uint8`, `int8`, or `float`. Ground-truth files use the same 8-byte header followed by row-major `uint32` neighbor IDs. Conversion utilities are included:

```bash
# SIFT bvecs -> uint8 bin
build/tests/utils/bvecs_to_bin bigann_base.bvecs bigann.bin

# DEEP fvecs -> float bin
build/tests/utils/fvecs_to_bin base.fvecs deep.bin

# Ground-truth ivecs -> uint32 bin
build/tests/utils/ivecs_to_bin idx_200M.ivecs 200M_gt.bin
```

### SIFT100M, SIFT1B, and DEEP100M

- **SIFT100M / SIFT1B**: Download from the [BIGANN dataset](http://corpus-texmex.irisa.fr/).
- **DEEP100M**: Prepare vectors and ground truth using [deep1b_gt](https://github.com/matsui528/deep1b_gt).

For a 100M + 100M online insertion experiment, prepare:

1. A 200M-vector dataset file (`[0, 100M)` for initial index, `[100M, 200M)` for online insertion).
2. A 100M-vector base file sliced from the 200M file.
3. A 10,000-vector query file.
4. Prefix ground-truth files named `gt_<inserted>.bin` (where `gt_0.bin` covers the initial 100M vectors).

**Step 1 — Slice the 100M base file:**

```bash
# Output is written as <input-file>100000000
build/tests/change_pts uint8 /data/sift/200M.bbin 100000000
mv /data/sift/200M.bbin100000000 /data/sift/100M.bbin

build/tests/change_pts float /data/deep/deep_200M.fbin 100000000
mv /data/deep/deep_200M.fbin100000000 /data/deep/deep_100M.fbin
```

**Step 2 — Build the initial disk index and generate identity tags:**

```bash
mkdir -p /data/indices/sift /data/indices/deep

# Syntax: build_disk_index <type> <base_bin> <index_prefix> <R> <L> <B_GiB> <M_GiB> <threads> <metric> <single_file>
build/tests/build_disk_index \
  uint8 /data/sift/100M.bbin /data/indices/sift/100M \
  96 128 3.3 256 "$(nproc)" l2 0

build/tests/build_disk_index \
  float /data/deep/deep_100M.fbin /data/indices/deep/100M \
  96 128 3.3 256 "$(nproc)" l2 0

# Generate identity tags required by the online update path
build/tests/gen_tags uint8 /data/sift/100M.bbin /data/indices/sift/100M false
build/tests/gen_tags float /data/deep/deep_100M.fbin /data/indices/deep/100M false
```

`B_GiB` sets the memory budget for PQ-compressed vectors and cached nodes (increase it for higher PQ bytes per vector), and `M_GiB` sets the build-time RAM budget. An update-ready index prefix contains:

```text
100M_disk.index
100M_disk.index.tags
100M_pq_compressed.bin
100M_pq_pivots.bin
```

**Step 3 — Prepare prefix ground truth:**

Filter a sufficiently deep full ground truth (computed over the complete 200M dataset) into per-step prefix files:

```bash
python3 scripts/dp/gen_prefix_truthsets_from_full.py \
  --full-gt /data/deep/200M_top1000.bin \
  --out-dir /data/indices/deep_gnd \
  --base-npts 100000000 \
  --insert-npts 100000000 \
  --step 10000000 \
  --topk 10
```

This creates `gt_0.bin`, `gt_10000000.bin`, ..., `gt_100000000.bin`. If a full ground-truth file is not available, `compute_groundtruth` can compute it (note: exhaustive computation at 200M scale is compute-intensive):

```bash
build/tests/utils/compute_groundtruth \
  float /data/deep/deep_200M.fbin /data/deep/deep_query.fbin 1000 \
  /data/deep/200M_top1000.bin
```

### LAION CAH100M-512D

For the high-dimensional workload (200M `float32` 512D text embeddings: 100M initial + 100M inserted + 10K held-out queries), follow the end-to-end guide in **[docs/LAION-tutorial.md](docs/LAION-tutorial.md)**, which covers shard downloading, format conversion, storage planning, index construction, and prefix ground-truth generation.

---

## 🚀 Running Experiments

Run all commands from the repository root. Every script supports environment-variable overrides so no source edits are needed to adapt to local paths.

| Workload | Dataset / Scale | Script | Driver Binary |
| --- | --- | --- | --- |
| Concurrent Insert & Search | SIFT100M (100M + 100M, `uint8`) | `scripts/test/insert_test_sfit100m.sh` | `test_insert_search` |
| Concurrent Insert & Search | DEEP100M (100M + 100M, `float`) | `scripts/test/insert_test_deep100m.sh` | `test_insert_search` |
| Concurrent Insert & Search | LAION CAH100M-512D (100M + 100M, `float`) | `scripts/test/insert_test_cah100m.sh` | `test_insert_search` |
| Billion-Scale Stress Test | SIFT1B (800M + 200M, `uint8`) | `scripts/test/insert_test_sfit1b.sh` | `test_insert_search` |
| Mixed Insert/Delete Workload | SIFT100M (`uint8`) | `scripts/test/insert_delete_workload.sh` | `overall_performance` |

### SIFT100M

*(The filename `insert_test_sfit100m.sh` is preserved for backward compatibility.)*

```bash
THREAD_COUNTS_LIST="32" \
DATA_BIN=/data/sift/200M.bbin \
QUERY_BIN=/data/sift/bigann_query.bbin \
INDEX_PREFIX=/data/indices/sift/100M \
GT_PREFIX_DIR=/data/indices/sift_gnd \
OUT_DIR="$PWD/data/sift100m" \
bash scripts/test/insert_test_sfit100m.sh
```

### DEEP100M

```bash
THREAD_COUNTS_LIST="32" \
DATA_BIN=/data/deep/deep_200M.fbin \
QUERY_BIN=/data/deep/deep_query.fbin \
INDEX_PREFIX=/data/indices/deep/100M \
GT_PREFIX_DIR=/data/indices/deep_gnd \
OUT_DIR="$PWD/data/deep100m" \
bash scripts/test/insert_test_deep100m.sh
```

### LAION CAH100M-512D

After completing [docs/LAION-tutorial.md](docs/LAION-tutorial.md):

```bash
DATA_ROOT=/data/CAH100M-512D \
DATA_BIN=/data/CAH100M-512D/cah200M_text.bin \
QUERY_BIN=/data/CAH100M-512D/cah_query_10k.bin \
INDEX_PREFIX=/data/CAH100M-512D/indices_upd/100M \
GT_PREFIX_DIR=/data/CAH100M-512D/gnd/100M_100M_q10000_topk_10Mstep \
INSERT_THREADS=32 SEARCH_THREADS=32 \
bash scripts/test/insert_test_cah100m.sh
```

### SIFT1B (800M + 200M Stress Test)

*(The filename `insert_test_sfit1b.sh` is preserved for backward compatibility.)*

```bash
DATA_BIN=/data/sift1b/1000M.bbin \
QUERY_BIN=/data/sift1b/bigann_query.bbin \
INDEX_PREFIX=/data/indices/sift800m/800M \
GT_PREFIX_DIR=/data/indices/sift1b_gnd/800M_topk \
INSERT_THREADS=24 SEARCH_THREADS=32 \
OUT_DIR="$PWD/data/sift1b" \
bash scripts/test/insert_test_sfit1b.sh
```

### Mixed Insert / Delete Workload

```bash
DATA_BIN=/data/sift/200M.bbin \
QUERY_BIN=/data/sift/bigann_query.bbin \
INDEX_PREFIX=/data/indices/sift/100M \
GT_PREFIX_DIR=/data/indices/sift_gnd/search_insert_delete_workload \
STEP=100 LSEARCH_LIST="20 30" \
OUT_DIR="$PWD/data/mixed_workload" \
bash scripts/test/insert_delete_workload.sh
```

### Key Configuration Variables

| Variable | Description | Typical Value |
| --- | --- | ---: |
| `THREAD_COUNTS_LIST` / `INSERT_THREADS` | Concurrent insertion thread count(s) | `32` |
| `SEARCH_THREADS` | Concurrent query thread count | `32` |
| `L_DISK` | Disk-index construction/search list bound | `128` (`160` on SIFT1B) |
| `VECS_PER_STEP` | Number of vectors inserted per step | `10000000` |
| `NUM_STEPS` | Number of insertion steps | `10` (`20` on SIFT1B) |
| `SEARCH_BEAMWIDTH` | Concurrent SSD reads per search query | `8` |
| `LSEARCH_LIST` | Space-separated search list sizes `Ls` reported | dataset-specific |
| `OUT_DIR` | Directory where experiment logs are saved | `$PWD/data/...` |

Each run logs search QPS, latency percentiles (mean / P50 / P90 / P95 / P99 / P99.9), Recall@10, mean SSD I/Os, insertion throughput and latency percentiles, and RSS memory consumption.

---

## 🔄 Crash Recovery Tests

AsymANN supports sequential write-ahead recovery logging for *WarmGraph* so buffered reverse edges can be reconstructed exactly after a crash. Recovery logging is disabled by default in the main benchmarks and enabled explicitly by the recovery scripts:

| Dataset | Recovery Script |
| --- | --- |
| SIFT100M | `scripts/test/crash_recovery_sift100m.sh` |
| DEEP100M | `scripts/test/crash_recovery_deep100m.sh` |
| LAION CAH100M-512D | `scripts/test/crash_recovery_cah100m.sh` |

Example (DEEP100M):

```bash
DATA_BIN=/data/deep/deep_200M.fbin \
QUERY_BIN=/data/deep/deep_query.fbin \
INDEX_PREFIX=/data/indices/deep/100M \
GT_PREFIX_DIR=/data/indices/deep_gnd \
WARM_RECOVERY_LOG_DIR="$PWD/data/recovery_logs" \
OUT_DIR="$PWD/data/recovery_out" \
bash scripts/test/crash_recovery_deep100m.sh
```

Relevant environment variables:

| Variable | Description | Default in Recovery Scripts |
| --- | --- | ---: |
| `WARM_RECOVERY_LOG_ENABLE` | Enable WarmGraph recovery logging (`0` / `1`) | `1` |
| `WARM_RECOVERY_LOG_DIR` | Directory for sequential recovery log files | `$PWD/data/AsymANN-CrashRecovery/logs` |
| `WARM_RECOVERY_LOG_FSYNC` | `fsync` each flushed log block (`0` / `1`) | `0` |
| `WARM_RECOVERY_LOG_BLOCK_MB` | Log flush block size (MiB) | `4` |
| `WARM_RECOVERY_LOG_QUEUE_LIMIT_MB` | In-memory log queue limit (MiB) | `1024` |
| `WARM_RECOVERY_TEST_AFTER_INSERTS` | Drop & recover WarmGraph after inserts (`0` / `1`) | `1` |

---

## 📁 Repository Layout

```text
AsymANN/
├── AsymANN_logo.png
├── CMakeLists.txt / setup.py
├── build.sh / build_flags.sh        # Release build helper scripts
├── LICENSE / NOTICE.txt             # Apache-2.0 license and third-party attributions
├── include/                         # Public headers and core data structures
│   ├── warm_graph.h                 #   WarmGraph: compact in-memory reverse-edge buffer
│   ├── warm_recovery_logger.h       #   Sequential write-ahead recovery logger
│   ├── ssd_index.h                  #   Disk index, PQ table, and page layout
│   └── v2/                          #   Dynamic index, page cache, lock table, journal
├── src/
│   ├── search/                      # SSD beam/page/pipe search and warm pre-beam search
│   ├── update/                      # Direct insert, WarmGraph maintenance, delete/merge, recovery
│   └── utils/                       # I/O reader, distance kernels, PQ partitioning, monitoring
├── tests/                           # Index builders, benchmark drivers, and CTest unit tests
│   └── utils/                       # Binary format converters and ground-truth utilities
├── scripts/
│   ├── dp/                          # Dataset download, conversion, index prep, and GT helpers
│   └── test/                        # Main concurrent insert/search, mixed workload, and recovery scripts
├── docs/
│   ├── AsymANN_FAST27.pdf           # FAST '27 paper (PDF)
│   ├── assets/                      # Vector logo, mascot icon, and ATMP architecture animation
│   └── LAION-tutorial.md            # Step-by-step LAION CAH100M-512D reproduction guide
├── python/                          # pybind11 bindings
└── third_party/liburing/            # Bundled liburing source
```

---

## 📖 Citation

If you use AsymANN in your research, please cite our FAST '27 paper:

```bibtex
@inproceedings{asymann_fast27,
  title     = {{AsymANN}: Enabling Fast Update and Search for Graph-based Vector Index with Asymmetric Topology Consistency},
  author    = {Bing Tian, Jianhao Mu, Haikun Liu, Lin Gu, Xiangrui Yang, Zhuohui Duan, Xiaofei Liao, Hai Jin},
  booktitle = {Proceedings of the 25th USENIX Conference on File and Storage Technologies (FAST '27)},
  year      = {2027},
  publisher = {USENIX Association}
}
```

## 🙏 Acknowledgements

AsymANN builds upon [OdinANN](https://github.com/MachineLearningSystem/26FAST-PipeANN), which in turn builds upon [PipeANN](https://github.com/thustorage/PipeANN), [DiskANN](https://github.com/microsoft/DiskANN), and [NSG](https://github.com/ZJULearning/nsg). We sincerely thank the authors and maintainers of these projects.

## 📄 License

Released under the [Apache License 2.0](LICENSE). See [NOTICE.txt](NOTICE.txt) for third-party copyright and license attributions.
