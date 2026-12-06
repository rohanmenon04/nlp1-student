#!/bin/bash
#SBATCH --job-name=sampling
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out

# Q1 sampling parameters: greedy decoding vs sampling at several temperatures and top-p values,
# 0-shot on the 2000-tweet dev set. Each tweet gets 5 samples; the prediction is their majority vote.
# Submit from the repo root:  sbatch part3/sampling.sh
set -e
date '+[%H:%M:%S-%d/%m/%y]'

source .venv/bin/activate
OUT=part3/predictions/sampling
DEV=part3/data/dev_set.pkl

python3 part3/utils/generate.py --input_path "${DEV}" --fold 0 --output_path "${OUT}/greedy"
for T in 0.5 1.0 1.5; do
  for P in 1.0 0.9; do
    python3 part3/utils/generate.py --input_path "${DEV}" --fold 0 \
      --temperature "${T}" --top_p "${P}" --n_samples 5 --output_path "${OUT}/T${T}_p${P}"
  done
done

python3 - <<'EOF'
import glob, json, sys
from sklearn.metrics import f1_score
sys.path.insert(0, "part3/utils")
from prompts import parse_answer
for path in sorted(glob.glob("part3/predictions/sampling/*/*.json")):
    d = list(json.load(open(path)).values())
    y = [v["label"] for v in d]
    vote = [v["predicted_label"] for v in d]
    one = [parse_answer(v["generated_string"]) for v in d]  # a single sample, no vote
    share = [round(vote.count(c) / len(vote), 3) for c in (0, 1, 2)]
    f1 = lambda p: f1_score(y, p, labels=[0, 1, 2], average="macro")
    print(f"{path.split('/')[-2]:>12}  macro-F1 vote {f1(vote):.3f}  single sample {f1(one):.3f}  predicted neg/neu/pos {share}")
EOF

date '+[%H:%M:%S-%d/%m/%y]'
