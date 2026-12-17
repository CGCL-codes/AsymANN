#!/usr/bin/env bash
set -euo pipefail

CWD=$(pwd)
ROOT_DIR=$(cd "$(dirname "$0")/../.." && pwd)

DATA_TYPE=${DATA_TYPE:-uint8}
DATA_ROOT=${DATA_ROOT:-${ANN_DATA_ROOT:-$ROOT_DIR/data}/SIFT1B_data}
DATA_BIN=${DATA_BIN:-$DATA_ROOT/200M.bbin}
QUERY_BIN=${QUERY_BIN:-$DATA_ROOT/100M_query.bbin}
INDEX_PREFIX=${INDEX_PREFIX:-${ANN_INDEX_ROOT:-$ROOT_DIR/indices}/SIFT1B/100M}
GT_PREFIX_DIR=${GT_PREFIX_DIR:-${ANN_GT_ROOT:-${ANN_INDEX_ROOT:-$ROOT_DIR/indices}}/SIFT1B_gnd/1B_topk_search_insert_delete_workload}

L_DISK=${L_DISK:-128}
RECALL_AT=${RECALL_AT:-10}
BEAMWIDTH=${BEAMWIDTH:-4}
STEP=${STEP:-100}
LSEARCH_LIST=${LSEARCH_LIST:-"20 30"}

OUT_DIR=${OUT_DIR:-$CWD/data}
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
rm -f "${INDEX_PREFIX}_shadow1"*
rm -f "${INDEX_PREFIX}_merge"*

log="$OUT_DIR/AsymANN-workload-change.txt"
echo "Writing log to $log"

build/tests/overall_performance "$DATA_TYPE" \
  "$DATA_BIN" \
  "$L_DISK" \
  "$INDEX_PREFIX" \
  "$QUERY_BIN" \
  "$GT_PREFIX_DIR" \
  "$RECALL_AT" "$BEAMWIDTH" "$STEP" $LSEARCH_LIST \
  |& tee "$log"

rm -f "${INDEX_PREFIX}_mem"*
rm -f "${INDEX_PREFIX}temp0"*
rm -f "${INDEX_PREFIX}_shadow"*
rm -f "${INDEX_PREFIX}_shadow1"*
rm -f "${INDEX_PREFIX}_merge"*
