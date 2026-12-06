"""
Q4: the project 1 baseline (BPE bag-of-words + logistic regression, the "P1 BoW + logistic" system in
compare.py) on the robustness test sets.

Trains once on fold 0's training data, then saves label log-probabilities for fold 0's validation set
(a sanity check against the project 1 result) and for every set in part3/data/robustness/, in the same
npz format as prompt_sweep.py, so paraphrase_analysis.py can compare it with the LLMs.

Run from the repo root (after make_robustness_sets.py):
    python -m part3.baseline_robustness
"""
import glob
import os
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from part1.models import ARCH_CONFIG, encode  # same BPE encoder and solver settings as project 1

CV = "part3/data/cross_validation_sets.pkl"
SETS = "part3/data/robustness"
OUT = "part3/predictions/baselines"
NAME = "bow-logistic"

fold0 = pickle.load(open(CV, "rb"))[0][0]
X_tr = encode("bow", [t for t, _ in fold0["training"]])
y_tr = np.array([l for _, l in fold0["training"]])
# the same model as part1.models.fit_predict_logistic, built here so we can also read its probabilities
model = LogisticRegression(solver="saga", max_iter=ARCH_CONFIG["logistic"]["max_iter"], random_state=0).fit(X_tr, y_tr)

test_sets = {"validation": fold0["validation"]}
for path in sorted(glob.glob(f"{SETS}/*.pkl")):
    test_sets[os.path.basename(path)[:-4]] = pickle.load(open(path, "rb"))[0][0]["validation"]

for name, items in test_sets.items():
    y = np.array([l for _, l in items])
    logprobs = model.predict_log_proba(encode("bow", [t for t, _ in items]))
    f1 = f1_score(y, logprobs.argmax(1), labels=[0, 1, 2], average="macro")
    os.makedirs(f"{OUT}/{name}", exist_ok=True)
    np.savez(f"{OUT}/{name}/{NAME}_0.npz", logprobs=logprobs, labels=y)
    print(f"{name:>20}: n={len(y):>5}  macro-F1 {f1:.3f}")
