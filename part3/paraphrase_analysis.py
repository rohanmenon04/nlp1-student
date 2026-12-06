"""
Q4(b): how robust are the classifiers to paraphrasing?

For each system it compares its predictions on the 300 original tweets with its predictions on their
DIPPER paraphrases (row i of one set is the paraphrase of row i of the other):
    - macro-F1 / accuracy on originals vs paraphrases, with a paired bootstrap 95% CI for the difference
    - consistency: share of tweets whose predicted label does not change
    - which labels the predictions flip between, and consistency per gold class

It also writes part3/results/paraphrase_quality_check.csv: 50 random pairs to label by hand
(same_sentiment = yes/no). Once filled in, rerunning this script reports how many paraphrases kept the
sentiment, and each system's consistency on just those.

Systems are given as  --system NAME ORIGINAL_SCORES PARAPHRASE_SCORES  (npz files with "logprobs",
as written by prompt_sweep.py --tag, baseline_robustness.py or robustness-lora.sh). Default: every system in
DEFAULT whose score files exist.

Run from the repo root:
    python -m part3.paraphrase_analysis
    python -m part3.paraphrase_analysis --system "LoRA 0.5B r8" path/orig.npz path/para.npz
"""
import argparse
import csv
import json
import os
import random

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

SCORES = "part3/predictions/prompt_sweep"
PROMPT_NPZ = "qwen-0.5b-instruct_words_neg-neu-pos_k0_seed0_0.npz"
PARAPHRASES = "part3/data/paraphrases/DipperParaphraser/0/paraphrases.json"
QUALITY = "part3/results/paraphrase_quality_check.csv"
OUT = "part3/results/paraphrase_robustness.csv"
PAIRS_OUT = "part3/results/paraphrase_consistency_pairs.csv"
SHORT = ["neg", "neu", "pos"]

p = argparse.ArgumentParser()
p.add_argument("--system", nargs=3, action="append", metavar=("NAME", "ORIGINAL_NPZ", "PARAPHRASE_NPZ"))
p.add_argument("--n_boot", type=int, default=2000)
args = p.parse_args()
# default: every system whose scores exist for both sets
DEFAULT = {
    "P1 BoW + logistic": "part3/predictions/baselines/{s}/bow-logistic_0.npz",
    "P3 0-shot words": f"{SCORES}/{{s}}/{PROMPT_NPZ}",
    "P3 LoRA 0.5B r8 (answer-only)": "part3/predictions/lora/{s}/qwen-0.5b-instruct_r8_a16_qkvo_lr0.0002_nall_seed0_ans_0.npz",
    "P3 LoRA 1.5B r8 (answer-only)": "part3/predictions/lora/{s}/qwen-1.5b-instruct_r8_a16_qkvo_lr0.0002_nall_seed0_ans_0.npz",
}
systems = args.system or [[name, pat.format(s="paraphrase-original"), pat.format(s="paraphrase-dipper")]
                          for name, pat in DEFAULT.items()
                          if os.path.exists(pat.format(s="paraphrase-original")) and os.path.exists(pat.format(s="paraphrase-dipper"))]

para = json.load(open(PARAPHRASES))
y = np.array([x["label"] for x in para])
f1 = lambda gold, pred: f1_score(gold, pred, labels=[0, 1, 2], average="macro")

# ---- hand-check sheet: written once, never overwritten (it is filled in by hand)
if not os.path.exists(QUALITY):
    rows = sorted(random.Random(0).sample(range(len(para)), 50))
    with open(QUALITY, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "label", "original", "paraphrase", "same_sentiment", "notes"])
        for i in rows:
            w.writerow([i, SHORT[para[i]["label"]], para[i]["sentence"], " ".join(para[i]["paraphrased_sentence"].split()), "", ""])
    print(f"wrote {QUALITY}: fill in same_sentiment (yes/no) for each row, then rerun\n")
checked = {int(r["row"]): r["same_sentiment"].strip().lower() == "yes"
           for r in csv.DictReader(open(QUALITY)) if r["same_sentiment"].strip()}
if checked:
    print(f"hand check: {sum(checked.values())}/{len(checked)} paraphrases keep the sentiment\n")

results, unchanged = [], {}
rng = np.random.default_rng(0)
for name, orig_path, para_path in systems:
    lo, lp = np.load(orig_path), np.load(para_path)
    assert (lo["labels"] == y).all() and (lp["labels"] == y).all(), f"{name}: score files don't match the paraphrase order"
    po, pp = lo["logprobs"].argmax(1), lp["logprobs"].argmax(1)

    # paired bootstrap over tweets for the F1 difference
    idx = rng.integers(0, len(y), size=(args.n_boot, len(y)))
    diffs = np.array([f1(y[i], pp[i]) - f1(y[i], po[i]) for i in idx])
    same = po == pp
    unchanged[name] = same
    row = {
        "system": name, "n": len(y),
        "F1 original": f1(y, po), "F1 paraphrase": f1(y, pp), "F1 change": f1(y, pp) - f1(y, po),
        "F1 change 95% CI low": np.percentile(diffs, 2.5), "F1 change 95% CI high": np.percentile(diffs, 97.5),
        "acc original": accuracy_score(y, po), "acc paraphrase": accuracy_score(y, pp),
        "consistency": same.mean(),
        "consistency when original correct": same[po == y].mean(),
        **{f"consistency gold {s}": same[y == c].mean() for c, s in enumerate(SHORT)},
        # how far the whole probability distribution moves (total variation distance, 0 = identical)
        "mean prob shift": 0.5 * np.abs(np.exp(lo["logprobs"]) - np.exp(lp["logprobs"])).sum(1).mean(),
    }
    if checked:
        keep = np.array([i for i, ok in checked.items() if ok])
        row["consistency (hand-checked, sentiment kept)"] = same[keep].mean()
    results.append(row)

    print(f"=== {name} ===")
    print(f"macro-F1  original {row['F1 original']:.3f}  paraphrase {row['F1 paraphrase']:.3f}  "
          f"change {row['F1 change']:+.3f}  (95% CI {row['F1 change 95% CI low']:+.3f} to {row['F1 change 95% CI high']:+.3f})")
    print(f"consistency {row['consistency']:.1%} of predictions unchanged "
          f"({row['consistency when original correct']:.1%} when the original was right); "
          + ", ".join(f"gold {s} {row[f'consistency gold {s}']:.0%}" for s in SHORT))
    flips = np.zeros((3, 3), int)
    np.add.at(flips, (po, pp), 1)
    print("predicted on original (rows) -> on paraphrase (columns):")
    print("        " + "".join(f"{s:>6}" for s in SHORT))
    for c, s in enumerate(SHORT):
        print(f"  {s:>5} " + "".join(f"{v:>6}" for v in flips[c]))
    print()

# ---- is one system more consistent than another? paired bootstrap over the same tweets
pairs = []
boot = rng.integers(0, len(y), size=(args.n_boot, len(y)))
for (a, sa), (b, sb) in [(x, z) for i, x in enumerate(unchanged.items()) for z in list(unchanged.items())[i + 1:]]:
    d = (sb[boot].astype(float) - sa[boot]).mean(1)
    pairs.append({"A": a, "B": b, "consistency B - A": sb.mean() - sa.mean(),
                  "95% CI low": np.percentile(d, 2.5), "95% CI high": np.percentile(d, 97.5), "P(B more consistent)": (d > 0).mean()})
    print(f"{b} vs {a}: consistency {sb.mean() - sa.mean():+.1%} "
          f"(95% CI {np.percentile(d, 2.5):+.1%} to {np.percentile(d, 97.5):+.1%}), P(B more consistent) {(d > 0).mean():.3f}")
if pairs:
    with open(PAIRS_OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in pairs)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0]))
    w.writeheader()
    w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in results)
print("saved", OUT)
