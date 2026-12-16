#!/usr/bin/env bash
#SBATCH --job-name=rlo2-cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load StdEnv/2023 python/3.11
source "${RLO2_VENV:-$HOME/venvs/rlo2}/bin/activate"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
git rev-parse HEAD
python -c 'import numpy,scipy; print("numpy",numpy.__version__,"scipy",scipy.__version__)'
srun --cpu-bind=cores python -m unittest discover -s tests_rlo2 -v
srun --cpu-bind=cores python -m rlo2 smoke
srun --cpu-bind=cores python -m rlo2 bench --device env-only --family mixed
