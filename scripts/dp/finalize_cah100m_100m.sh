#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/../.." && pwd)

DATA_ROOT=${DATA_ROOT:-${ANN_DATA_ROOT:-$ROOT_DIR/data}/CAH100M-512D}
BUILD_BIN=${BUILD_BIN:-$DATA_ROOT/cah100M_text_base.bin}

BASE_NPTS=${BASE_NPTS:-100000000}
INSERT_NPTS=${INSERT_NPTS:-100000000}
DIM=${DIM:-512}
VECS_PER_STEP=${VECS_PER_STEP:-10000000}

INDEX_ROOT=${INDEX_ROOT:-${INDEX_UPD_ROOT:-${ANN_INDEX_ROOT:-$DATA_ROOT/indices_upd}}}
INDEX_PREFIX=${INDEX_PREFIX:-${INDEX_UPD_PREFIX:-$INDEX_ROOT/100M}}

GT_ROOT=${GT_ROOT:-$DATA_ROOT/gnd}
FULL_GT=${FULL_GT:-$GT_ROOT/cah200M_q10000_top10000.bin}
GT_PREFIX_DIR=${GT_PREFIX_DIR:-$GT_ROOT/100M_100M_q10000_topk_10Mstep}
TARGET_TOPK=${TARGET_TOPK:-10}

GEN_PREFIX_SCRIPT=${GEN_PREFIX_SCRIPT:-$ROOT_DIR/scripts/dp/gen_prefix_truthsets_from_full.py}

for f in "$BUILD_BIN" "${INDEX_PREFIX}_disk.index" "${INDEX_PREFIX}_pq_compressed.bin" "${INDEX_PREFIX}_pq_pivots.bin"; do
  if [[ ! -f "$f" ]]; then
    echo "Missing required file: $f"
    exit 1
  fi
done

expected_build_size=$((8 + BASE_NPTS * DIM * 4))
if [[ "$(stat -c %s "$BUILD_BIN")" != "$expected_build_size" ]]; then
  echo "Bad build bin size: $BUILD_BIN"
  echo "Expected: $expected_build_size"
  echo "Actual:   $(stat -c %s "$BUILD_BIN")"
  exit 1
fi

mkdir -p "$GT_ROOT" "$GT_PREFIX_DIR"

echo "Generating disk tags for final update prefix: $INDEX_PREFIX"
build/tests/gen_tags float "$BUILD_BIN" "$INDEX_PREFIX" false

if [[ -f "$FULL_GT" ]]; then
  echo "Generating prefix truthsets in $GT_PREFIX_DIR"
  if [[ ! -f "$GEN_PREFIX_SCRIPT" ]]; then
    echo "Missing prefix GT helper: $GEN_PREFIX_SCRIPT"
    exit 1
  fi
  python3 "$GEN_PREFIX_SCRIPT" \
    --full-gt "$FULL_GT" \
    --out-dir "$GT_PREFIX_DIR" \
    --base-npts "$BASE_NPTS" \
    --insert-npts "$INSERT_NPTS" \
    --step "$VECS_PER_STEP" \
    --topk "$TARGET_TOPK"
else
  echo "No full GT found at $FULL_GT"
  echo "Skipping prefix truthset generation. test_insert_search will run without recall."
fi

echo "Done."
echo "BUILD_BIN=$BUILD_BIN"
echo "INDEX_PREFIX=$INDEX_PREFIX"
echo "GT_PREFIX_DIR=$GT_PREFIX_DIR"
