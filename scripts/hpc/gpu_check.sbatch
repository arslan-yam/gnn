#!/bin/bash
# Does torch in env gnn-gpu run on the V100 (sm_70)? Fails fast if not; then see REVIEWER_EXPERIMENTS.md, cluster section.
#SBATCH -J gnn-gpucheck
#SBATCH -o logs/%x.%j.out
#SBATCH -c 2
#SBATCH -t 00:15:00
#SBATCH --gpus=1
#SBATCH --constraint=type_a|type_b|type_c
set -e
cd "$SLURM_SUBMIT_DIR"
export GNN_ENV=gnn-gpu
source scripts/hpc/env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python3 - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "archs", torch.cuda.get_arch_list())
assert torch.cuda.is_available(), "no CUDA device"
print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
x = torch.randn(512, 512, device="cuda")
print("matmul ok", float((x @ x).sum().cpu()))
PY
ls data/raw/peptides_func/peptidesfunc/train.pt data/raw/peptides_func/peptidesfunc/val.pt data/raw/peptides_func/peptidesfunc/test.pt
echo "gpu check OK"
