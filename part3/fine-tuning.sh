#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out

# Submit from the repo root:  sbatch part3/fine-tuning.sh
set -e

date '+[%H:%M:%S-%d/%m/%y]'

FOLD=${1:-0}   # pass another fold as an argument: sbatch part3/fine-tuning.sh 1
MODEL_NAME="qwen-0.5b-instruct"
INPUT_PATH="part3/data/cross_validation_sets.pkl"
OUTPUT_DIR="part3/lora-models"

echo "Activating environment"
source .venv/bin/activate

echo "Starting fine-tuning"
python3 part3/utils/fine_tuning.py \
  --fold "${FOLD}" \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --use_bf16 \
  --save_strategy no \
  --per_device_train_batch_size 64 \
  --per_device_eval_batch_size 64

date '+[%H:%M:%S-%d/%m/%y]'
