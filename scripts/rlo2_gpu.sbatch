#!/usr/bin/env bash
#SBATCH --job-name=rlo2-gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load StdEnv/2023 python/3.11
source "${RLO2_VENV:-$HOME/venvs/rlo2}/bin/activate"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
git rev-parse HEAD
srun python -c 'import torch; print(torch.__version__,torch.version.cuda); assert torch.cuda.is_available(), "CUDA is required"'
srun --cpu-bind=cores python -m unittest discover -s tests_rlo2 -p test_encoder.py -v
srun --cpu-bind=cores python -m rlo2 bench --device cuda --family mixed --batch 8
srun --cpu-bind=cores python -m rlo2 bench --device cuda --family cvrp --axis extrapolation --batch 8
