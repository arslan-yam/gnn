#!/usr/bin/env bash
# Reviewer checks A-C (REVIEWER_EXPERIMENTS.md). Run from anywhere: the script moves to the repository root.
#   ./scripts/run_reviewer.sh synthetic   B0 + C0, no training (CPU, ~7 min on 2 cores)
#   ./scripts/run_reviewer.sh b           B1 training           (CPU; PILOT=1: seed 0 only)
#   ./scripts/run_reviewer.sh c           C training            (CPU; PILOT=1: seed 0 only)
#   ./scripts/run_reviewer.sh analyze     B1 + C analyses and summaries (CPU)
#   ./scripts/run_reviewer.sh pilot       b, c and analyze on seed 0
#   ./scripts/run_reviewer.sh full        b, c and analyze on all seeds (resumes the pilot)
#   ./scripts/run_reviewer.sh peptides    A: Peptides-func seeds 1 and 2 (GPU if available; env E8_DEVICE to force one)
#   ./scripts/run_reviewer.sh summary     summaries and tables from the existing result files
# Cores: $SLURM_CPUS_PER_TASK inside a Slurm job, else all cores. WORKERS (training processes) defaults to that number
# under Slurm and to one less outside it; NUMBA_NUM_THREADS (analyses) defaults to it.
set -e
cd "$(dirname "$0")/.."
mkdir -p results
CORES=${SLURM_CPUS_PER_TASK:-$(python3 -c "import os; print(os.cpu_count() or 2)")}
if [ -n "$SLURM_CPUS_PER_TASK" ]; then DEFAULT_WORKERS=$CORES; else DEFAULT_WORKERS=$((CORES > 1 ? CORES - 1 : 1)); fi
export WORKERS=${WORKERS:-$DEFAULT_WORKERS}
export NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-$CORES}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
if [ "${PILOT:-0}" = 1 ]; then export RV_SEEDS=${RV_SEEDS:-0}; fi
py() { python3 -W ignore -m "$@"; }
stamp() { echo "[$(date '+%F %T')] $* (cores $CORES, workers $WORKERS, numba threads $NUMBA_NUM_THREADS, seeds ${RV_SEEDS:-all})"; }

train_b() { stamp "B1 train"; py experiments.exp_layerwise train >> results/log_layerwise_train.txt 2>&1; }
train_c() { stamp "C train"; py experiments.exp_value train >> results/log_value_train.txt 2>&1; }
analyze() {
  stamp "B1 analyze"; py experiments.exp_layerwise analyze summary >> results/log_layerwise_analyze.txt 2>&1
  stamp "C analyze"; py experiments.exp_value analyze summary >> results/log_value_analyze.txt 2>&1
}

case "${1:-}" in
  synthetic)
    stamp "B0"; py experiments.exp_layerwise synthetic > results/log_layerwise_synthetic${RV_SUFFIX}.txt 2>&1
    stamp "C0"; py experiments.exp_value synthetic > results/log_value_synthetic${RV_SUFFIX}.txt 2>&1
    ;;
  b) train_b ;;
  c) train_c ;;
  analyze) analyze ;;
  pilot) export RV_SEEDS=${RV_SEEDS:-0}; train_b; train_c; analyze ;;
  full) train_b; train_c; analyze ;;
  peptides)
    rm -rf results/real_E8_claims
    stamp "A: Peptides-func seeds ${E8_PEP_SEEDS:-1,2}, device ${E8_DEVICE:-auto}"
    E8_PEP_SEEDS=${E8_PEP_SEEDS:-1,2} py experiments.exp_real peptides >> results/log_E8_peptides_seeds.txt 2>&1
    python3 -W ignore paper/make_tables.py > /dev/null
    ;;
  summary)
    py experiments.exp_layerwise summary
    py experiments.exp_value summary
    python3 -W ignore paper/make_tables.py > /dev/null
    ;;
  *)
    sed -n '2,12p' "$0"; exit 1
    ;;
esac
stamp "done: $1"
