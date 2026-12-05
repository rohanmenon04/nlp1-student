#!/bin/bash
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out

# Submit from the repo root:
#   sbatch part3/evaluate-lora.sh            # fold 0, every run in part3/lora-models
#   sbatch part3/evaluate-lora.sh 2          # fold 2
#   sbatch part3/evaluate-lora.sh 0 --runs part3/lora-models/*_ans
set -e
date '+[%H:%M:%S-%d/%m/%y]'

FOLD=${1:-0}
shift || true

source .venv/bin/activate
python3 part3/utils/evaluate_lora.py --fold "${FOLD}" "$@"

date '+[%H:%M:%S-%d/%m/%y]'