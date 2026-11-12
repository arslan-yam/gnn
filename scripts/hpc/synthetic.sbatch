#!/bin/bash
# B0 + C0 (no training) into results/*_synthetic_hpc.json, to compare with the committed results/*_synthetic.json
# (REVIEWER_EXPERIMENTS.md, cluster section).
#SBATCH -J gnn-synthetic
#SBATCH -o logs/%x.%j.out
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH --constraint=type_d
set -e
cd "$SLURM_SUBMIT_DIR"
source scripts/hpc/env.sh
export RV_SUFFIX=_hpc
$GTIME ./scripts/run_reviewer.sh synthetic
