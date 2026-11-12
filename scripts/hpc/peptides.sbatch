#!/bin/bash
# A: Peptides-func seeds 1 and 2 on one V100 (env gnn-gpu). About 11 h on the M1 for both seeds; the V100 should be faster.
# Must end before the monthly maintenance (last working day of the month): the job would restart from scratch.
#SBATCH -J gnn-peptides
#SBATCH -o logs/%x.%j.out
#SBATCH -c 4
#SBATCH -t 3-00:00:00
#SBATCH --gpus=1
#SBATCH --constraint=type_a|type_b|type_c
set -e
cd "$SLURM_SUBMIT_DIR"
export GNN_ENV=gnn-gpu
source scripts/hpc/env.sh
export E8_DEVICE=cuda E8_THREADS=$SLURM_CPUS_PER_TASK
$GTIME ./scripts/run_reviewer.sh peptides
