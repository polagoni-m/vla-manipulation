#!/bin/bash
# The timing runs of results/gpu_scale, in one go on an otherwise idle machine.
#   bash scripts/gpu_scale/timing_session.sh [workers]
# Can be interrupted and started again: finished points are kept and skipped.
# Every script records versions, driver, clocks, temperature and load next to its numbers.
set -eu
cd "$(dirname "$0")/../.."
W=${1:-12}
NOTE="idle machine, $W workers"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
S=scripts/gpu_scale
date; uptime
python $S/benchmark.py clock --note "session start"
python $S/benchmark.py tune --repeats 5 --note "$NOTE"
python $S/benchmark.py sweep --backends cpu,warp,mjx --workers "$W" --repeats 5 --heat 600 --note "$NOTE"
python $S/improvements.py --repeats 5 --note "$NOTE"
python $S/legacy_check.py --part ladder --repeats 5 --note "$NOTE"
python $S/robustness.py run --episodes 51200 --workers "$W" --note "$NOTE"
python $S/benchmark.py clock --note "session end"
date; uptime
