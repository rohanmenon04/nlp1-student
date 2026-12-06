#!/bin/bash
#SBATCH --job-name=prompt-sweep
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out

# Q1 prompting experiments; arguments go to prompt_sweep.py. Submit from the repo root:
#   sbatch part3/prompt-sweep.sh --experiment instructions                      # dev set
#   sbatch part3/prompt-sweep.sh --experiment demos --variant base              # dev set
#   sbatch part3/prompt-sweep.sh --experiment final --variant base --k 0        # all 5 folds
# Results: part3/results/prompt_sweep.csv
set -e
date '+[%H:%M:%S-%d/%m/%y]'

source .venv/bin/activate
python3 part3/utils/prompt_sweep.py "$@"

date '+[%H:%M:%S-%d/%m/%y]'
