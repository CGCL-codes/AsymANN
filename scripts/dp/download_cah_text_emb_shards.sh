#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/../.." && pwd)

ROOT=${ROOT:-${ANN_DATA_ROOT:-$ROOT_DIR/data}/CAH100M-512D}
SHARD_DIR=${SHARD_DIR:-$ROOT/raw/text_emb}
LOG_DIR=${LOG_DIR:-$ROOT/logs}
BASE_URL=${BASE_URL:-https://deploy.laion.ai/8f83b608504d46bb81708ec86e912220/embeddings/text_emb}
DATA_NPTS=${DATA_NPTS:-200000000}
QUERY_NPTS=${QUERY_NPTS:-10000}
DIM=${DIM:-512}
DTYPE_BYTES=${DTYPE_BYTES:-2}

mkdir -p "$SHARD_DIR" "$LOG_DIR"

INDEX_HTML="$SHARD_DIR/index.html"
MANIFEST="$SHARD_DIR/text_emb_manifest.tsv"
REQUIRED="$SHARD_DIR/text_emb_required.tsv"

curl -fL --retry 10 --retry-delay 5 -o "$INDEX_HTML" "$BASE_URL/"

python3 - "$INDEX_HTML" "$MANIFEST" "$REQUIRED" "$BASE_URL" "$DATA_NPTS" "$QUERY_NPTS" "$DIM" "$DTYPE_BYTES" <<'PY'
import html
import re
import sys
from pathlib import Path

index_html = Path(sys.argv[1])
manifest = Path(sys.argv[2])
required = Path(sys.argv[3])
base_url = sys.argv[4].rstrip("/")
data_npts = int(sys.argv[5])
query_npts = int(sys.argv[6])
dim = int(sys.argv[7])
dtype_bytes = int(sys.argv[8])
target = data_npts + query_npts

text = index_html.read_text(encoding="utf-8", errors="replace")
items = []
pattern = re.compile(r'href="(text_emb_(\d+)\.npy)".*?\s(\d+)\s*(?:\n|$)')
for match in pattern.finditer(text):
    name = html.unescape(match.group(1))
    idx = int(match.group(2))
    size = int(match.group(3))
    rows = (size - 128) // (dim * dtype_bytes)
    if rows <= 0:
        continue
    items.append((idx, name, size, rows, f"{base_url}/{name}"))

if not items:
    raise SystemExit(f"No text_emb_*.npy entries found in {index_html}")

items.sort(key=lambda x: x[0])
cum = 0
required_items = []
for item in items:
    cum += item[3]
    required_items.append((*item, cum))
    if cum >= target:
        break

if cum < target:
    raise SystemExit(f"Only {cum} rows available, need {target}")

with manifest.open("w", encoding="utf-8") as f:
    f.write("idx\tname\tsize\trows\tcum_rows\turl\n")
    running = 0
    for idx, name, size, rows, url in items:
        running += rows
        f.write(f"{idx}\t{name}\t{size}\t{rows}\t{running}\t{url}\n")

with required.open("w", encoding="utf-8") as f:
    f.write("idx\tname\tsize\trows\tcum_rows\turl\n")
    for idx, name, size, rows, url, cum_rows in required_items:
        f.write(f"{idx}\t{name}\t{size}\t{rows}\t{cum_rows}\t{url}\n")

print(f"available_shards={len(items)}")
print(f"available_rows={sum(x[3] for x in items)}")
print(f"target_rows={target}")
print(f"required_shards={len(required_items)}")
print(f"last_required={required_items[-1][1]}")
print(f"covered_rows={required_items[-1][-1]}")
PY

tail -n +2 "$REQUIRED" | while IFS=$'\t' read -r idx name size rows cum_rows url; do
  out="$SHARD_DIR/$name"
  echo "Downloading $name rows=$rows cum_rows=$cum_rows size=$size"

  if [[ -f "$out" ]]; then
    current_size=$(stat -c %s "$out")
    if (( current_size == size )); then
      echo "Already complete: $out"
      continue
    fi
    if (( current_size < 1024 )); then
      echo "Removing suspicious small file: $out ($current_size bytes)"
      rm -f "$out"
    fi
  fi

  curl -fL --retry 20 --retry-delay 10 --retry-connrefused -C - -o "$out" "$url"

  final_size=$(stat -c %s "$out")
  if (( final_size != size )); then
    echo "Bad size for $out: got $final_size, expected $size"
    exit 1
  fi
done

echo "Done."
echo "SHARD_DIR=$SHARD_DIR"
echo "REQUIRED=$REQUIRED"
