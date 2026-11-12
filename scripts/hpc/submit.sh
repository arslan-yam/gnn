#!/usr/bin/env bash
# Submit the reviewer checks to Slurm (run on the login node, from anywhere in the repository):
#   scripts/hpc/submit.sh <project> pilot      smoke -> B0+C0, B1 and C on seed 0 -> analyses
#   scripts/hpc/submit.sh <project> full       smoke -> B0+C0, B1 and C on all seeds -> analyses (reuses a finished pilot)
#   scripts/hpc/submit.sh <project> peptides   GPU check -> A (Peptides seeds 1, 2)
# <project> is the -A account of the jobs (command mp on the cluster).
set -e
cd "$(dirname "$0")/../.."
[ $# -eq 2 ] || { sed -n '2,6p' "$0"; exit 1; }
ACC="-A $1"
mkdir -p logs
sub() { sbatch --parsable $ACC "$@"; }
case "$2" in
  pilot|full)
    PILOT=0; [ "$2" = pilot ] && PILOT=1
    smoke=$(sub scripts/hpc/smoke.sbatch)
    syn=$(sub --dependency=afterok:$smoke scripts/hpc/synthetic.sbatch)
    b=$(sub --dependency=afterok:$smoke --export=ALL,PILOT=$PILOT scripts/hpc/train_b.sbatch)
    c=$(sub --dependency=afterok:$smoke --export=ALL,PILOT=$PILOT scripts/hpc/train_c.sbatch)
    an=$(sub --dependency=afterok:$b:$c --export=ALL,PILOT=$PILOT scripts/hpc/analyze.sbatch)
    echo "submitted ($2): smoke $smoke, synthetic $syn, train_b $b, train_c $c, analyze $an"
    ;;
  peptides)
    chk=$(sub scripts/hpc/gpu_check.sbatch)
    pep=$(sub --dependency=afterok:$chk scripts/hpc/peptides.sbatch)
    echo "submitted: gpu_check $chk, peptides $pep"
    ;;
  *) sed -n '2,6p' "$0"; exit 1 ;;
esac
echo "watch: squeue -u \$USER; logs in logs/ and results/log_*.txt"
