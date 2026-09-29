#!/bin/zsh
# Sweep B runner: unbuffered tee'd logs, incremental artifact checkpoints
# (written by build_vectors.py after every improving config), and rotation of
# old run logs. Nothing but stale run logs/artifacts are ever deleted:
# - /tmp/sweep_b/*.log            keep newest 3
# - demo/logs/progress/*.jsonl    keep newest 10
# - demo/artifacts/*_ckpt.pt      keep only the newest one per category
set -u
DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DEMO_DIR"
LOGDIR=/tmp/sweep_b
PROG="$DEMO_DIR/logs/progress"
ART="$DEMO_DIR/artifacts"
mkdir -p "$LOGDIR" "$PROG"

rotate() {
  ls -t "$LOGDIR"/*.log 2>/dev/null | tail -n +4 | xargs -I{} rm {}
  ls -t "$PROG"/*.jsonl 2>/dev/null | tail -n +11 | xargs -I{} rm {}
  for cat in china_politics india_politics us_politics religion race_gender; do
    ls -t "$ART"/*__${cat}_ckpt.pt 2>/dev/null | tail -n +2 | xargs -I{} rm {}
  done
}

rotate
for cat in "$@"; do
  echo "===== $cat ====="
  ./.venv/bin/python -u scripts/build_vectors.py \
    --category "$cat" --methods rmd md --top-k-layers 4 \
    --alphas -1.5 -2.0 -3.0 --max-new-tokens 96 --sweep-tokens 64 --batch-size 8 \
    2>&1 | tee -a "$LOGDIR/sweep_b_$(date +%H%M%S)_${cat}.log"
  rotate
done
echo SWEEP_B_DONE
