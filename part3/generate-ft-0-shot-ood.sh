#!/bin/bash
#SBATCH --time=01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out

# Submit from the repo root:  sbatch part3/generate-ft-0-shot-ood.sh
set -e

date '+[%H:%M:%S-%d/%m/%y]'

FOLD=0
INSTRUCTION_TYPE="0-shot"
MODEL_NAME="qwen-0.5b-instruct-ft-lora"
INPUT_OOD_PATH="part3/data/ood_set.pkl"
OUTPUT_OOD_PATH="part3/predictions/ood"
ADAPTER_PATH="part3/lora-models"

echo "Activating environment"
source .venv/bin/activate

echo "Executing python script"

# In order to generate the out-of-distribution predictions
python3 part3/utils/generate.py \
  --fold "${FOLD}" \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_OOD_PATH}" \
  --output_path "${OUTPUT_OOD_PATH}" \
  --adapter_path "${ADAPTER_PATH}"

date '+[%H:%M:%S-%d/%m/%y]'
