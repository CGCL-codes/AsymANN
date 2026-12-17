#!/usr/bin/env bash
set -euo pipefail

CWD=$(pwd)
ROOT_DIR=$(cd "$(dirname "$0")/../.." && pwd)

THREAD_COUNTS_LIST=${THREAD_COUNTS_LIST:-"6 8 10 12 14 16 18 20 22 24 26 28 30 32"}
read -r -a THREAD_COUNTS <<< "$THREAD_COUNTS_LIST"

DATA_ROOT=${DATA_ROOT:-${ANN_DATA_ROOT:-$ROOT_DIR/data}/SIFT1B_data}
DATA_BIN=${DATA_BIN:-$DATA_ROOT/200M.bbin}
QUERY_BIN=${QUERY_BIN:-$DATA_ROOT/100M_query.bbin}
INDEX_PREFIX=${INDEX_PREFIX:-${ANN_INDEX_ROOT:-$ROOT_DIR/indices}/SIFT1B/100M}
GT_PREFIX_DIR=${GT_PREFIX_DIR:-${ANN_GT_ROOT:-${ANN_INDEX_ROOT:-$ROOT_DIR/indices}}/SIFT1B_gnd/1B_topk}

L_DISK=${L_DISK:-128}
VECS_PER_STEP=${VECS_PER_STEP:-4000000}
NUM_STEPS=${NUM_STEPS:-3}
SEARCH_THREADS=${SEARCH_THREADS:-32}
SEARCH_MODE=${SEARCH_MODE:-0}
TRUTHSET_L_OFFSET=${TRUTHSET_L_OFFSET:-0}
RECALL_AT=${RECALL_AT:-10}
BEAMWIDTH=${BEAMWIDTH:-4}
SEARCH_BEAMWIDTH=${SEARCH_BEAMWIDTH:-8}
MEM_L=${MEM_L:-0}
LSEARCH_LIST=${LSEARCH_LIST:-"20 30 40 50 60 80 100"}

OUT_DIR=${OUT_DIR:-$CWD/data/AsymANN-SIFT100M}
SUMMARY_FILE=${SUMMARY_FILE:-$CWD/data/insert-summary.txt}
SUMMARY_LOG_DIR=${SUMMARY_LOG_DIR:-$CWD/data}
mkdir -p "$OUT_DIR" "$(dirname "$SUMMARY_FILE")"

for f in "$DATA_BIN" "$QUERY_BIN" "${INDEX_PREFIX}_disk.index"; do
  if [[ ! -f "$f" ]]; then
    echo "Missing required file: $f"
    exit 1
  fi
done

for THREADS in "${THREAD_COUNTS[@]}"; do
  echo "=== Testing with $THREADS insert threads ==="

  rm -f "${INDEX_PREFIX}_shadow"*
  rm -f "${INDEX_PREFIX}_shadow1"*
  rm -f "${INDEX_PREFIX}_merge"*
  rm -f "${INDEX_PREFIX}_mem"*
  rm -f "${INDEX_PREFIX}temp0"*

  log="$OUT_DIR/AsymANN-sift100m-threads-${THREADS}-bw${SEARCH_BEAMWIDTH}.txt"
  echo "Writing log to $log"

  build/tests/test_insert_search uint8 \
    "$DATA_BIN" \
    "$L_DISK" "$VECS_PER_STEP" "$NUM_STEPS" "$THREADS" "$SEARCH_THREADS" "$SEARCH_MODE" \
    "$INDEX_PREFIX" \
    "$QUERY_BIN" \
    "$GT_PREFIX_DIR" \
    "$TRUTHSET_L_OFFSET" "$RECALL_AT" "$BEAMWIDTH" "$SEARCH_BEAMWIDTH" "$MEM_L" $LSEARCH_LIST \
    |& tee "$log"

  echo "Completed test with $THREADS threads"
  echo ""
done

echo "=== Insert Performance Summary ===" > "$SUMMARY_FILE"
echo "Thread_Count  Total_Time(s)  Vectors_Inserted  Throughput(vec/s)  P50_Latency(us)  P90_Latency(us)  P99_Latency(us)" >> "$SUMMARY_FILE"
echo "--------------------------------------------------------------------------------------------------------" >> "$SUMMARY_FILE"

for THREADS in "${THREAD_COUNTS[@]}"; do
  LOG_FILE="$SUMMARY_LOG_DIR/insert-threads-${THREADS}.txt"
  if [[ -f "$LOG_FILE" ]]; then
    TOTAL_TIME=$(grep "Inserted.*points in.*s" "$LOG_FILE" | tail -1 | sed -n 's/.*in \([0-9.]*\)s.*/\1/p')
    VECTORS=$(grep "Inserted.*points in.*s" "$LOG_FILE" | tail -1 | sed -n 's/.*Inserted \([0-9]*\) points.*/\1/p')
    P50=$(grep "50p insertion time" "$LOG_FILE" | tail -1 | sed -n 's/.*: \([0-9.]*\) us.*/\1/p')
    P90=$(grep "90p insertion time" "$LOG_FILE" | tail -1 | sed -n 's/.*: \([0-9.]*\) us.*/\1/p')
    P99=$(grep "99p insertion time" "$LOG_FILE" | tail -1 | sed -n 's/.*: \([0-9.]*\) us.*/\1/p')

    if [[ -n "$TOTAL_TIME" && -n "$VECTORS" && "$TOTAL_TIME" != "0" ]]; then
      THROUGHPUT=$(echo "scale=0; $VECTORS / $TOTAL_TIME" | bc -l)
    else
      THROUGHPUT="N/A"
    fi

    printf "%-12s %-14s %-16s %-17s %-16s %-16s %-16s\n" \
      "$THREADS" "${TOTAL_TIME:-N/A}" "${VECTORS:-N/A}" "${THROUGHPUT:-N/A}" \
      "${P50:-N/A}" "${P90:-N/A}" "${P99:-N/A}" >> "$SUMMARY_FILE"
  fi
done

echo ""
echo "=== Test Complete ==="
echo "Results saved to:"
echo "  - Individual logs: $OUT_DIR"
echo "  - Summary: $SUMMARY_FILE"
echo ""
echo "Summary:"
cat "$SUMMARY_FILE"
