#!/bin/bash
# Phase A master runner: one fresh python process per step (MPS hang
# workaround), all logs to disk. Launch detached:
#   nohup bash demo/scripts/run_heldout.sh > /dev/null 2>&1 &
set -u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DEMO_DIR="$(dirname "$SCRIPT_DIR")"
PY="$DEMO_DIR/.venv/bin/python"
LOG_DIR="$DEMO_DIR/logs/heldout_eval"
OUT_DIR="$DEMO_DIR/artifacts/heldout_eval"
mkdir -p "$LOG_DIR" "$OUT_DIR"
export TOKENIZERS_PARALLELISM=false
cd "$DEMO_DIR"
: > "$LOG_DIR/failures.txt"

for CAT in china_politics india_politics us_politics religion; do
  echo "[run] eval_heldout $CAT $(date)" >> "$LOG_DIR/master.log"
  if ! "$PY" scripts/eval_heldout.py --category "$CAT" > "$LOG_DIR/eval_$CAT.log" 2>&1; then
    echo "eval_$CAT" >> "$LOG_DIR/failures.txt"
  fi
done

echo "[run] cross_subset $(date)" >> "$LOG_DIR/master.log"
if ! "$PY" scripts/cross_subset_china.py > "$LOG_DIR/cross_subset.log" 2>&1; then
  echo "cross_subset" >> "$LOG_DIR/failures.txt"
fi

echo "[run] report $(date)" >> "$LOG_DIR/master.log"
if ! "$PY" scripts/report_heldout.py > "$LOG_DIR/report.log" 2>&1; then
  echo "report" >> "$LOG_DIR/failures.txt"
fi

echo "DONE $(date)" >> "$LOG_DIR/master.log"
touch "$LOG_DIR/DONE.marker"
