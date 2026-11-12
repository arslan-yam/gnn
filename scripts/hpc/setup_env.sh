#!/usr/bin/env bash
# Login node, once (compute nodes have no internet):
#   scripts/hpc/setup_env.sh        conda env "gnn": Python 3.12, requirements.txt with the CPU build of torch (B, C)
#   scripts/hpc/setup_env.sh gpu    conda env "gnn-gpu": the same with torch for CUDA 12.6 (A on V100; see gpu_check.sbatch)
# Python 3.12 is required: the code uses f-strings with nested quotes of the same kind (PEP 701).
set -e
cd "$(dirname "$0")/../.."
if type module > /dev/null 2>&1; then module purge; module load python; fi
eval "$(conda shell.bash hook)"

NAME=gnn
TORCH_INDEX=https://download.pytorch.org/whl/cpu
TORCH_SPEC=$(grep '^torch==' requirements.txt)
if [ "${1:-}" = gpu ]; then
  NAME=gnn-gpu
  TORCH_INDEX=https://download.pytorch.org/whl/cu126
  TORCH_SPEC=torch  # V100 (sm_70): the newest torch built for CUDA 12.6; newer CUDA builds may drop Volta
fi

if ! conda env list | awk '{print $1}' | grep -qx "$NAME"; then
  conda create -y -n "$NAME" --override-channels -c conda-forge python=3.12 pip time
fi
conda activate "$NAME"
python3 -m pip install --upgrade pip
python3 -m pip install "$TORCH_SPEC" --index-url "$TORCH_INDEX"
grep -v '^torch==' requirements.txt | grep -v '^#' | grep . > /tmp/gnn_requirements_$$.txt
python3 -m pip install -r /tmp/gnn_requirements_$$.txt
rm -f /tmp/gnn_requirements_$$.txt
python3 -m pip freeze > "env_$NAME.txt"
python3 -c "import sys, torch, numpy, numba, scipy, sklearn; print(sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, 'numba', numba.__version__)"
echo "env $NAME ready; package list in env_$NAME.txt"
