# Sourced by every Slurm job (scripts/hpc/*.sbatch): conda env and thread counts from the job's allocation.
# GNN_ENV=gnn-gpu selects the GPU env made by setup_env.sh gpu.
if type module > /dev/null 2>&1; then module purge > /dev/null 2>&1; module load python > /dev/null 2>&1; fi
eval "$(conda shell.bash hook)"
conda activate "${GNN_ENV:-gnn}"
export NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ -x "$CONDA_PREFIX/bin/time" ]; then GTIME="$CONDA_PREFIX/bin/time -v"; elif [ -x /usr/bin/time ]; then GTIME="/usr/bin/time -v"; else GTIME=""; fi
echo "[env] $(hostname) job ${SLURM_JOB_ID:-none} cores ${SLURM_CPUS_PER_TASK:-?} env $CONDA_DEFAULT_ENV python $(python3 -V 2>&1 | cut -d' ' -f2) commit $(git rev-parse --short HEAD 2>/dev/null)"
