#!/usr/bin/env bash
set -euo pipefail

CWD=$(pwd)
ROOT_DIR=$(cd "$(dirname "$0")/../.." && pwd)

ASYNC_BEAM_ENABLE=${ASYNC_BEAM_ENABLE:-1}

DATA_ROOT=${DATA_ROOT:-${ANN_DATA_ROOT:-$ROOT_DIR/data}/CAH100M-512D}
DATA_BIN=${DATA_BIN:-$DATA_ROOT/cah200M_text.bin}
QUERY_BIN=${QUERY_BIN:-$DATA_ROOT/cah_query_10k.bin}
INDEX_PREFIX=${INDEX_PREFIX:-${ANN_INDEX_ROOT:-$ROOT_DIR/indices}/CAH100M-512D/100M}
GT_PREFIX_DIR=${GT_PREFIX_DIR:-$DATA_ROOT/gnd/100M_100M_q10000_topk_10Mstep}

L_DISK=${L_DISK:-128}
VECS_PER_STEP=${VECS_PER_STEP:-10000000}
NUM_STEPS=${NUM_STEPS:-10}
INSERT_THREADS=${INSERT_THREADS:-32}
SEARCH_THREADS=${SEARCH_THREADS:-32}
SEARCH_MODE=${SEARCH_MODE:-0}
TRUTHSET_L_OFFSET=${TRUTHSET_L_OFFSET:-0}
RECALL_AT=${RECALL_AT:-10}
BEAMWIDTH=${BEAMWIDTH:-4}
SEARCH_BEAMWIDTH=${SEARCH_BEAMWIDTH:-8}
MEM_L=${MEM_L:-0}
LSEARCH_LIST=${LSEARCH_LIST:-"20 30 40 50"}

OUT_DIR=${OUT_DIR:-$CWD/data/cah100m-insert}
mkdir -p "$OUT_DIR"

for f in "$DATA_BIN" "$QUERY_BIN" "${INDEX_PREFIX}_disk.index"; do
  if [[ ! -f "$f" ]]; then
    echo "Missing required file: $f"
    exit 1
  fi
done

if [[ ! -f "$GT_PREFIX_DIR/gt_0.bin" ]]; then
  echo "GT_PREFIX_DIR has no gt_0.bin: $GT_PREFIX_DIR"
  echo "Continuing without recall; Recall@ columns are not meaningful."
fi

rm -f "${INDEX_PREFIX}_shadow"*
rm -f "${INDEX_PREFIX}_merge"*
rm -f "${INDEX_PREFIX}_mem"*
rm -f "${INDEX_PREFIX}temp0"*

log="$OUT_DIR/AsymANN_cah100m_insert_threads_${INSERT_THREADS}_step${VECS_PER_STEP}_n${NUM_STEPS}.txt"
echo "Writing log to $log"

build/tests/test_insert_search float \
  "$DATA_BIN" \
  "$L_DISK" "$VECS_PER_STEP" "$NUM_STEPS" "$INSERT_THREADS" "$SEARCH_THREADS" "$SEARCH_MODE" \
  "$INDEX_PREFIX" \
  "$QUERY_BIN" \
  "$GT_PREFIX_DIR" \
  "$TRUTHSET_L_OFFSET" "$RECALL_AT" "$BEAMWIDTH" "$SEARCH_BEAMWIDTH" "$MEM_L" $LSEARCH_LIST \
  |& tee "$log"
