#!/bin/bash
#SBATCH --job-name=robustness-lora
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_mig
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out

# Q4: score the fold 0 LoRA adapters on every robustness set in part3/data/robustness/
# (paraphrase originals and paraphrases, later the stress tests). Submit from the repo root:
#   sbatch part3/robustness-lora.sh
# Scores are copied to part3/predictions/lora/<set>/<run>_0.npz (part3/lora-models is gitignored).
set -e
date '+[%H:%M:%S-%d/%m/%y]'

source .venv/bin/activate
python3 -m part3.make_robustness_sets

RUNS="qwen-0.5b-instruct_r8_a16_qkvo_lr0.0002_nall_seed0_ans qwen-1.5b-instruct_r8_a16_qkvo_lr0.0002_nall_seed0_ans"
for SET in part3/data/robustness/*.pkl; do
  TAG=$(basename "${SET}" .pkl)
  for RUN in ${RUNS}; do
    python3 part3/utils/evaluate_lora.py --fold 0 --runs "part3/lora-models/${RUN}" \
      --input_path "${SET}" --tag "${TAG}" --overwrite
    mkdir -p "part3/predictions/lora/${TAG}"
    cp part3/lora-models/${RUN}/*-fold-0/eval_probs_${TAG}.npz "part3/predictions/lora/${TAG}/${RUN}_0.npz"
  done
done

date '+[%H:%M:%S-%d/%m/%y]'
