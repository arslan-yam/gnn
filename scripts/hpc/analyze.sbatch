#!/bin/bash
# B1 + C analyses (every network run to 4000 layers, numba on 8 threads) and the summaries. Resumable.
#SBATCH -J gnn-analyze
#SBATCH -o logs/%x.%j.out
#SBATCH -c 8
#SBATCH -t 1-00:00:00
#SBATCH --constraint=type_d
set -e
cd "$SLURM_SUBMIT_DIR"
source scripts/hpc/env.sh
$GTIME ./scripts/run_reviewer.sh analyze
