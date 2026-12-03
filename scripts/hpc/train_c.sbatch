#!/bin/bash
# C training on a whole type_d node (48 single-threaded workers). PILOT=1: seed 0 only. Resumable like train_b.
#SBATCH -J gnn-train-c
#SBATCH -o logs/%x.%j.out
#SBATCH -c 48
#SBATCH -t 1-00:00:00
#SBATCH --constraint=type_d
set -e
cd "$SLURM_SUBMIT_DIR"
source scripts/hpc/env.sh
$GTIME ./scripts/run_reviewer.sh c
