#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/../.." && pwd)

DATA_ROOT=${DATA_ROOT:-${ANN_DATA_ROOT:-$ROOT_DIR/data}/CAH100M-512D}
FULL_GT=${FULL_GT:-$DATA_ROOT/gnd/cah200M_q10000_top10000.bin}
OUT_DIR=${OUT_DIR:-$DATA_ROOT/gnd/100M_100M_q10000_topk_1Mstep}

BASE_NPTS=${BASE_NPTS:-100000000}
INSERT_NPTS=${INSERT_NPTS:-100000000}
STEP=${STEP:-1000000}
TOPK=${TOPK:-10}

GEN_PREFIX_SCRIPT=${GEN_PREFIX_SCRIPT:-$ROOT_DIR/scripts/dp/gen_prefix_truthsets_from_full.py}

if [[ ! -f "$FULL_GT" ]]; then
  echo "Missing full GT: $FULL_GT"
  exit 1
fi

if [[ ! -f "$GEN_PREFIX_SCRIPT" ]]; then
  echo "Missing prefix GT helper: $GEN_PREFIX_SCRIPT"
  exit 1
fi

mkdir -p "$OUT_DIR"

python3 "$GEN_PREFIX_SCRIPT" \
  --full-gt "$FULL_GT" \
  --out-dir "$OUT_DIR" \
  --base-npts "$BASE_NPTS" \
  --insert-npts "$INSERT_NPTS" \
  --step "$STEP" \
  --topk "$TOPK"

echo "Done."
echo "FULL_GT=$FULL_GT"
echo "OUT_DIR=$OUT_DIR"
