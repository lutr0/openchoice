#!/usr/bin/env bash
# OpenChoice v2 — Full Local Gate-0 Smoke & Mathematical Verification Script
# Runs ALL offline v1 + v2 unit tests (runtime, trainer, bench, gpugrab),
# Gate E0 mock verification (verifying SHA-256 receipt integrity),
# and `gpugrab plan` dry-run verification.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

OUT_DIR="${GATE0_OUT_DIR:-/tmp/openchoice_gate0_e0}"
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"

echo "=== [Gate-0 1/4] Running Full OpenChoice v1 + v2 Unit Suite (.venv) ==="
uv run --group dev python -m unittest discover -s tests -p "test_*.py" -v

echo ""
echo "=== [Gate-0 2/4] Running Full PyTorch v2 Training Suite ==="
if python3 -c "import torch" >/dev/null 2>&1; then
  python3 -m unittest tests/test_v2_training.py -v
else
  echo "[Gate-0] Notice: system python3 lacks torch; torch-only tests already covered when torch is installed."
fi

echo ""
echo "=== [Gate-0 3/4] Running Offline Gate E0 Bake-Off Verification ==="
uv run --group dev python -m bench.run_e0 \
  --suite quick_offline \
  --adapters mock_perfect,mock_overconfident,mock_uniform,mock_biased,mock_decline \
  --output "${OUT_DIR}"

uv run --group dev python -c '
import json, sys
from pathlib import Path
from bench.tasks.schema import canonical_json, sha256_hex

out = Path(sys.argv[1])
receipt_file = out / "e0_receipt.json"
report_file = out / "e0_report.md"
assert receipt_file.is_file(), "Missing e0_receipt.json"
assert report_file.is_file() and report_file.stat().st_size > 200, "Missing or empty e0_report.md"

data = json.loads(receipt_file.read_text(encoding="utf-8"))
claimed = data.pop("receipt_payload_sha256")
actual = sha256_hex(canonical_json(data))
assert claimed == actual, f"Receipt SHA-256 mismatch: {claimed} != {actual}"
assert abs(data["adapters"]["mock_perfect"]["aa_v21_composite"] - 100.0) < 1e-9
print(f"[Gate-0] Verified receipt SHA-256={claimed} and mock_perfect=100.00")
' "${OUT_DIR}"

echo ""
echo "=== [Gate-0 4/4] Checking gpugrab Dry-Run Plan ==="
uv run --group dev python "${ROOT_DIR}/scripts/gpugrab.py" plan --example

echo ""
echo "=== [Gate-0 PASS] All local Gate-0 checks succeeded ==="
