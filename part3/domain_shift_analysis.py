"""
Q4(a): domain shift. Every classifier was built for tweets (trained on, or prompts chosen on, tweet_eval).
How well does it do on Financial PhraseBank (financial news sentences, all annotators agreeing)?

For each system: macro-F1 in domain (fold 0 validation, 9523 tweets) vs out of domain (2264 sentences),
with a bootstrap 95% CI, the predicted vs true label distribution, per-class recall, and the confusion matrix.

It also tries one cheap fix that needs no labels: target-domain calibration, i.e. divide each prediction
by the model's average prediction on 100 unlabelled target sentences (evaluated on the remaining ones),
which removes a shift in how often the model predicts each label.

Run from the repo root (after make_robustness_sets.py and scoring the set with prompt_sweep.py --tag,
baseline_robustness.py and robustness-lora.sh):
    python -m part3.domain_shift_analysis
"""
import csv
import json
import os

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score

SET = "ood-finance"
OUT = "part3/results/domain_shift.csv"
SHORT = ["neg", "neu", "pos"]
N_UNLABELLED = 100  # unlabelled target sentences used to estimate the model's average prediction
PROMPT = "qwen-0.5b-instruct_words_neg-neu-pos_k0_seed0_0.npz"
LORA = "part3/lora-models/{run}/{model}-fold-0/eval.json"

# name -> (in-domain fold 0 scores: npz, or a LoRA eval.json with the F1 only; out-of-domain npz)
SYSTEMS = {
    "P1 BoW + logistic": ("part3/predictions/baselines/validation/bow-logistic_0.npz",
                          f"part3/predictions/baselines/{SET}/bow-logistic_0.npz"),
    "P3 0-shot words": (f"part3/predictions/prompt_sweep/{PROMPT}",
                        f"part3/predictions/prompt_sweep/{SET}/{PROMPT}"),
}
for size in ("0.5b", "1.5b"):
    run = f"qwen-{size}-instruct_r8_a16_qkvo_lr0.0002_nall_seed0_ans"
    SYSTEMS[f"P3 LoRA {size.upper()} r8 (answer-only)"] = (LORA.format(run=run, model=f"qwen-{size}-instruct"),
                                                          f"part3/predictions/lora/{SET}/{run}_0.npz")

f1 = lambda y, p: f1_score(y, p, labels=[0, 1, 2], average="macro")


def in_domain_f1(path):
    if path.endswith(".json"):
        return json.load(open(path))["macro_f1"]
    d = np.load(path)
    return f1(d["labels"], d["logprobs"].argmax(1))


rows = []
rng = np.random.default_rng(0)
for name, (ind_path, ood_path) in SYSTEMS.items():
    if not (os.path.exists(ind_path) and os.path.exists(ood_path)):
        print(f"(skipping {name}: no scores yet)")
        continue
    d = np.load(ood_path)
    y, probs = d["labels"], np.exp(d["logprobs"])
    pred = probs.argmax(1)
    # target-domain calibration: divide out the model's average prediction on N_UNLABELLED target sentences
    # (labels unused), evaluated on the other sentences; averaged over 20 random splits
    cal_f1s = []
    for _ in range(20):
        perm = rng.permutation(len(y))
        prior_idx, test_idx = perm[:N_UNLABELLED], perm[N_UNLABELLED:]
        cal_f1s.append(f1(y[test_idx], (probs[test_idx] / probs[prior_idx].mean(0)).argmax(1)))

    boot = rng.integers(0, len(y), size=(2000, len(y)))
    f1s = np.array([f1(y[i], pred[i]) for i in boot])
    ind = in_domain_f1(ind_path)
    row = {"system": name, "F1 in domain (tweets)": ind, "F1 out of domain (finance)": f1(y, pred),
           "F1 change": f1(y, pred) - ind,
           "OOD F1 95% CI low": np.percentile(f1s, 2.5), "OOD F1 95% CI high": np.percentile(f1s, 97.5),
           "OOD F1 target-calibrated": np.mean(cal_f1s), "OOD F1 target-calibrated sd": np.std(cal_f1s),
           **{f"recall {s}": r for s, r in zip(SHORT, recall_score(y, pred, labels=[0, 1, 2], average=None))},
           **{f"pred {s}": v for s, v in zip(SHORT, np.bincount(pred, minlength=3) / len(pred))}}
    rows.append(row)

    print(f"=== {name} ===")
    print(f"macro-F1  tweets {ind:.3f}  ->  finance {row['F1 out of domain (finance)']:.3f}  "
          f"(change {row['F1 change']:+.3f}; finance 95% CI {row['OOD F1 95% CI low']:.3f}-{row['OOD F1 95% CI high']:.3f})")
    print(f"target-domain calibrated ({N_UNLABELLED} unlabelled sentences): "
          f"{row['OOD F1 target-calibrated']:.3f} ± {row['OOD F1 target-calibrated sd']:.3f}")
    print("recall " + "  ".join(f"{s} {row[f'recall {s}']:.2f}" for s in SHORT)
          + "   predicted " + "/".join(f"{row[f'pred {s}']:.2f}" for s in SHORT)
          + "   true " + "/".join(f"{v:.2f}" for v in np.bincount(y, minlength=3) / len(y)))
    print("confusion (rows true, columns predicted):")
    for s, r in zip(SHORT, confusion_matrix(y, pred, labels=[0, 1, 2])):
        print(f"  {s:>4} " + "".join(f"{v:>6}" for v in r))
    print()

# reference: always predicting the majority class (neutral)
y = np.load(SYSTEMS["P1 BoW + logistic"][1])["labels"] if rows else None
if y is not None:
    print(f"reference: always 'neutral' on finance gets macro-F1 {f1(y, np.ones_like(y)):.3f}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
print("saved", OUT)
