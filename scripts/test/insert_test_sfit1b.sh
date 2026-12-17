#!/usr/bin/env bash
set -euo pipefail

CWD=$(pwd)
ROOT_DIR=$(cd "$(dirname "$0")/../.." && pwd)

DATA_ROOT=${DATA_ROOT:-${ANN_DATA_ROOT:-$ROOT_DIR/data}/SIFT1B_data}
DATA_BIN=${DATA_BIN:-$DATA_ROOT/1000M.bbin}
QUERY_BIN=${QUERY_BIN:-$DATA_ROOT/100M_query.bbin}
INDEX_PREFIX=${INDEX_PREFIX:-${ANN_INDEX_ROOT:-$ROOT_DIR/indices}/SIFT800M/800M}
GT_PREFIX_DIR=${GT_PREFIX_DIR:-${ANN_GT_ROOT:-${ANN_INDEX_ROOT:-$ROOT_DIR/indices}}/SIFT1B_gnd/800M_topk}

L_DISK=${L_DISK:-160}
VECS_PER_STEP=${VECS_PER_STEP:-10000000}
NUM_STEPS=${NUM_STEPS:-20}
INSERT_THREADS=${INSERT_THREADS:-24}
SEARCH_THREADS=${SEARCH_THREADS:-32}
SEARCH_MODE=${SEARCH_MODE:-0}
TRUTHSET_L_OFFSET=${TRUTHSET_L_OFFSET:-700000000}
RECALL_AT=${RECALL_AT:-10}
BEAMWIDTH=${BEAMWIDTH:-4}
SEARCH_BEAMWIDTH=${SEARCH_BEAMWIDTH:-8}
MEM_L=${MEM_L:-0}
LSEARCH_LIST=${LSEARCH_LIST:-"25"}

OUT_DIR=${OUT_DIR:-$CWD/data}
mkdir -p "$OUT_DIR"

for f in "$DATA_BIN" "$QUERY_BIN" "${INDEX_PREFIX}_disk.index"; do
  if [[ ! -f "$f" ]]; then
    echo "Missing required file: $f"
    exit 1
  fi
done

rm -f "${INDEX_PREFIX}_shadow"*
rm -f "${INDEX_PREFIX}_shadow1"*
rm -f "${INDEX_PREFIX}_merge"*

log="$OUT_DIR/AsymANN-sift1b-stress.txt"
echo "Writing log to $log"

build/tests/test_insert_search uint8 \
  "$DATA_BIN" \
  "$L_DISK" "$VECS_PER_STEP" "$NUM_STEPS" "$INSERT_THREADS" "$SEARCH_THREADS" "$SEARCH_MODE" \
  "$INDEX_PREFIX" \
  "$QUERY_BIN" \
  "$GT_PREFIX_DIR" \
  "$TRUTHSET_L_OFFSET" "$RECALL_AT" "$BEAMWIDTH" "$SEARCH_BEAMWIDTH" "$MEM_L" $LSEARCH_LIST \
  |& tee "$log"

rm -f "${INDEX_PREFIX}_mem"*
rm -f "${INDEX_PREFIX}temp0"*
rm -f "${INDEX_PREFIX}_shadow"*
rm -f "${INDEX_PREFIX}_shadow1"*
rm -f "${INDEX_PREFIX}_merge"*
