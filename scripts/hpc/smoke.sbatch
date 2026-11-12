#!/bin/bash
# Smoke test of B and C on the test partition (tiny settings, *_smoke files): the code runs on the cluster.
#SBATCH -J gnn-smoke
#SBATCH -o logs/%x.%j.out
#SBATCH -p test
#SBATCH -c 4
#SBATCH -t 00:30:00
set -e
cd "$SLURM_SUBMIT_DIR"
source scripts/hpc/env.sh
export RV_SMOKE=1 WORKERS=$SLURM_CPUS_PER_TASK
python3 -W ignore -m experiments.exp_layerwise synthetic train analyze summary
python3 -W ignore -m experiments.exp_value synthetic train analyze summary
echo "smoke OK"
