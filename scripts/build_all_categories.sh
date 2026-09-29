#!/usr/bin/env bash
# Sweep all steering categories sequentially (MPS is a single device).
set -uo pipefail
cd "$(dirname "$0")/.."
for cat in "$@"; do
  echo "===== category: $cat ====="
  .venv/bin/python -u scripts/build_vectors.py --category "$cat"
done
echo "ALL CATEGORIES DONE"
