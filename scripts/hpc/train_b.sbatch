#!/bin/bash
# B1 training on a whole type_d node (48 single-threaded workers). PILOT=1 (set by submit.sh pilot): seed 0 only.
# Resumable: a resubmitted job skips the finished runs in results/layerwise_train.json.
#SBATCH -J gnn-train-b
#SBATCH -o logs/%x.%j.out
#SBATCH -c 48
#SBATCH -t 1-00:00:00
#SBATCH --constraint=type_d
set -e
cd "$SLURM_SUBMIT_DIR"
source scripts/hpc/env.sh
$GTIME ./scripts/run_reviewer.sh b
