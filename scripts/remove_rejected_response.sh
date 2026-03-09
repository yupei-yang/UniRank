#!/usr/bin/env bash
set -euo pipefail

SRC_DIR="data"
OUT_DIR="grpo_data"

mkdir -p "${OUT_DIR}"

for f in "${SRC_DIR}"/*.jsonl; do
  out="${OUT_DIR}/$(basename "$f")"
  python3 - "$f" "$out" <<'PY'
import json, sys

inp, outp = sys.argv[1], sys.argv[2]

with open(inp, "r", encoding="utf-8") as fin, open(outp, "w", encoding="utf-8") as fout:
    for i, line in enumerate(fin, 1):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        obj.pop("rejected_response", None)  # remove if exists
        fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

print(f"[OK] {inp} -> {outp}")
PY
done
