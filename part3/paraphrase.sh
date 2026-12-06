#!/bin/bash
#SBATCH --time=01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out

# Submit from the repo root:  sbatch part3/paraphrase.sh
set -e

date '+[%H:%M:%S-%d/%m/%y]'

FOLD=0  
PARAPHRASE_MODEL="DipperParaphraser"
INPUT_PATH="part3/data/cross_validation_sets.pkl"
OUTPUT_PATH="part3/data/paraphrases"
NUM_SAMPLES_PER_CLASS=100

echo "Activating environment"
source .venv/bin/activate

python3 -m nltk.downloader punkt_tab
hf download kalpeshk2011/dipper-paraphraser-xxl --max-workers 1

echo "Starting paraphrasing"
python3 part3/utils/paraphrase.py \
  --paraphrase_model "${PARAPHRASE_MODEL}" \
  --fold "${FOLD}" \
  --input_path "${INPUT_PATH}" \
  --output_path "${OUTPUT_PATH}" \
  --num_samples_per_class "${NUM_SAMPLES_PER_CLASS}"

date '+[%H:%M:%S-%d/%m/%y]'
