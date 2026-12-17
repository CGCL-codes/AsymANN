#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/../.." && pwd)

DATA_ROOT=${DATA_ROOT:-${ANN_DATA_ROOT:-$ROOT_DIR/data}/CAH100M-512D}
BUILD_BIN=${BUILD_BIN:-$DATA_ROOT/cah100M_text_base.bin}

BASE_NPTS=${BASE_NPTS:-100000000}
DIM=${DIM:-512}

R=${R:-96}
L=${L:-128}
PQ_BYTES=${PQ_BYTES:-128}
CACHED_NODE_GB=${CACHED_NODE_GB:-0.25}
if [[ -z "${B:-}" ]]; then
  B=$(python3 - "$BASE_NPTS" "$PQ_BYTES" "$CACHED_NODE_GB" <<'PY'
import sys
npts = int(sys.argv[1])
pq_bytes = int(sys.argv[2])
cached_node_gb = float(sys.argv[3])
pq_gb = npts * pq_bytes / (1024 ** 3)
print(f"{pq_gb + cached_node_gb:.6f}")
PY
)
fi
M=${M:-500}
T=${T:-$(nproc)}
METRIC=${METRIC:-l2}

INDEX_ROOT=${INDEX_ROOT:-${INDEX_UPD_ROOT:-${ANN_INDEX_ROOT:-$DATA_ROOT/indices_upd}}}
INDEX_PREFIX=${INDEX_PREFIX:-${INDEX_UPD_PREFIX:-$INDEX_ROOT/100M}}
OVERWRITE_INDEX=${OVERWRITE_INDEX:-0}

if [[ ! -f "$BUILD_BIN" ]]; then
  echo "Missing required file: $BUILD_BIN"
  exit 1
fi

mkdir -p "$DATA_ROOT" "$(dirname "$INDEX_PREFIX")"

expected_build_size=$((8 + BASE_NPTS * DIM * 4))
if [[ "$(stat -c %s "$BUILD_BIN")" != "$expected_build_size" ]]; then
  echo "Bad build bin size: $BUILD_BIN"
  echo "Expected: $expected_build_size"
  echo "Actual:   $(stat -c %s "$BUILD_BIN")"
  exit 1
fi

if [[ -e "${INDEX_PREFIX}_disk.index" && "$OVERWRITE_INDEX" != "1" ]]; then
  echo "Index already exists: ${INDEX_PREFIX}_disk.index"
  echo "Set OVERWRITE_INDEX=1 if you intentionally want to rebuild it."
  exit 1
fi

echo "Building disk index directly at final update prefix: $INDEX_PREFIX"
echo "Index params: R=$R L=$L B=$B M=$M T=$T metric=$METRIC PQ_BYTES=$PQ_BYTES CACHED_NODE_GB=$CACHED_NODE_GB"
build/tests/build_disk_index float "$BUILD_BIN" "$INDEX_PREFIX" "$R" "$L" "$B" "$M" "$T" "$METRIC" 0

echo "Done."
echo "BUILD_BIN=$BUILD_BIN"
echo "INDEX_PREFIX=$INDEX_PREFIX"
echo "Next step: run scripts/dp/finalize_cah100m_100m.sh to create tags and prefix GT. No index copy is needed."
