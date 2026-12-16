#!/usr/bin/env bash
#SBATCH --job-name=rlo2-ref
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load StdEnv/2023 python/3.11
source "${RLO2_VENV:-$HOME/venvs/rlo2}/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
: "${RLO2_SPLIT_DIR:?Set the split directory containing manifest.json}"
chunk="${RLO2_CHUNK:-16}"
index=$(( ${SLURM_ARRAY_TASK_ID:-0} * chunk ))
git rev-parse HEAD
srun --cpu-bind=cores python -m rlo2 references --split-dir "$RLO2_SPLIT_DIR" --index "$index" --limit "$chunk" --time-limit 60
