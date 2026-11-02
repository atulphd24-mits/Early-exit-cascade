#!/usr/bin/env bash
# Wait until the other project's paper2_final jobs have finished, then run the pre-Milestone-5
# batch (the user asked not to compete with them for CPU). Polls once a minute.
cd "$(dirname "$0")/.."
echo "[wait] waiting for paper2_final to finish $(date '+%F %T')"
while pgrep -f "run_paper2_final.sh" >/dev/null || pgrep -f "scripts/paper2_final.py" >/dev/null; do
  sleep 60
done
echo "[wait] paper2_final finished $(date '+%F %T'); starting batch"
SKIP_PREPARE=1 ./scripts/run_premilestone5.sh
