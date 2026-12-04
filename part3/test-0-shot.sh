#!/bin/bash
#SBATCH --time=00:10:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out

# Submit from the repo root:  sbatch part3/test-0-shot.sh
set -e

date '+[%H:%M:%S-%d/%m/%y]'

INSTRUCTION_TYPE="0-shot"
MODEL_NAME="qwen-0.5b-instruct"
INPUT_ID_PATH="part3/data/cross_validation_sets.pkl"
OUTPUT_ID_PATH="part3/predictions/test"

echo "Activating environment"
source .venv/bin/activate

echo "Executing python script"
#Generating the in-distribution predictions
python3 part3/utils/generate.py \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_ID_PATH}" \
  --output_path "${OUTPUT_ID_PATH}" \
  --fold 0 \
  --limit 100

date '+[%H:%M:%S-%d/%m/%y]'
