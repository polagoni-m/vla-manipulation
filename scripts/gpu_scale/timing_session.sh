#!/bin/bash
# The timing runs of results/gpu_scale, in one go on an otherwise idle machine.
#   bash scripts/gpu_scale/timing_session.sh [workers]
# Can be interrupted and started again: finished points are kept and skipped, and the GPU is warmed
# up again before the next one. With PAUSE_FILE=<path> set, it stops before the next point (exit code
# 75) as soon as that file exists.
# QUICK=1 runs the same steps with tiny settings, to check that the whole chain works. Use it in a
# copy of the repository: it writes the same result files.
# Every script records versions, driver, clocks, temperature and load next to its numbers.
set -eu
cd "$(dirname "$0")/../.."
W=${1:-12}
NOTE="idle machine, $W workers"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
S=scripts/gpu_scale
TUNE="--repeats 5 --per-worker 32,128" SWEEP="--repeats 5 --heat 600" IMPROVE="--repeats 5 --heat 600" LADDER="--repeats 5" ROBUST="--episodes 24576 --heat 600"
if [ "${QUICK:-0}" = 1 ]; then
  TUNE="--repeats 2 --worker-list 1,$W --per-worker 16" SWEEP="--repeats 2 --sizes 1,64,1024 --heat 5"
  IMPROVE="--repeats 2 --n 256 --episodes 256" LADDER="--repeats 1" ROBUST="--episodes 2048 --n 1024 --replay 32 --flip-sample 8"
fi
date; uptime
python $S/benchmark.py clock --note "session start"
python $S/benchmark.py tune $TUNE --note "$NOTE"
python $S/benchmark.py sweep --backends cpu,warp,mjx --workers "$W" $SWEEP --note "$NOTE"
python $S/improvements.py $IMPROVE --note "$NOTE"
python $S/legacy_check.py --part ladder $LADDER --note "$NOTE"
python $S/robustness.py run $ROBUST --workers "$W" --note "$NOTE"
python $S/benchmark.py clock --note "session end"
date; uptime
