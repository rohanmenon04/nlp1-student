"""
Q4(c): negation stress test, CheckList-style directional expectations (Ribeiro et al., 2020).

Each of 300 short fold 0 tweets (100 per gold class) gets one negation inserted (part3/negation.py).
Negated tweets have no gold label, because negation does not simply flip sentiment ("not bad" is not
"good"), so instead we test the direction in which each system's prediction moves:
    positive tweets: p(positive) should go DOWN
    negative tweets: p(negative) should go DOWN
    neutral tweets:  the prediction should STAY neutral (negation alone is not negative sentiment)
The last one tests the error seen under domain shift, where the prompt called neutral financial
sentences with "not" negative.

Also writes part3/results/negation_quality_check.csv: 60 pairs (20 per class) to check by hand
(valid = yes/no, see the sheet's notes column). Once filled in, rerunning reports the validity rate and the
results on just the valid pairs.

Run from the repo root (after make_robustness_sets.py and scoring both negation sets):
    python -m part3.negation_analysis
"""
import csv
import os
import pickle
import random

import numpy as np

SETS = "part3/data/robustness"
QUALITY = "part3/results/negation_quality_check.csv"
OUT = "part3/results/negation_robustness.csv"
SHORT = ["neg", "neu", "pos"]
PROMPT = "qwen-0.5b-instruct_words_neg-neu-pos_k0_seed0_0.npz"
SYSTEMS = {
    "P1 BoW + logistic": "part3/predictions/baselines/{s}/bow-logistic_0.npz",
    "P3 0-shot words": "part3/predictions/prompt_sweep/{s}/" + PROMPT,
    "P3 LoRA 0.5B r8 (answer-only)": "part3/predictions/lora/{s}/qwen-0.5b-instruct_r8_a16_qkvo_lr0.0002_nall_seed0_ans_0.npz",
    "P3 LoRA 1.5B r8 (answer-only)": "part3/predictions/lora/{s}/qwen-1.5b-instruct_r8_a16_qkvo_lr0.0002_nall_seed0_ans_0.npz",
}

orig = pickle.load(open(f"{SETS}/negation-original.pkl", "rb"))[0][0]["validation"]
neg = pickle.load(open(f"{SETS}/negation-negated.pkl", "rb"))[0][0]["validation"]
y = np.array([l for _, l in orig])

# ---- hand-check sheet: written once, never overwritten
if not os.path.exists(QUALITY):
    rows = sorted(i for c in range(3) for i in random.Random(0).sample([j for j in range(len(y)) if y[j] == c], 20))
    with open(QUALITY, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "label", "original", "negated", "valid", "notes"])
        for i in rows:
            w.writerow([i, SHORT[y[i]], orig[i][0], neg[i][0], "", ""])
    print(f"wrote {QUALITY}: valid = yes if the negated tweet is grammatical enough to read AND "
          "(pos/neg) the negation hits the statement carrying the sentiment, or (neu) it is still neutral\n")
checked = {int(r["row"]): r["valid"].strip().lower() == "yes" for r in csv.DictReader(open(QUALITY)) if r["valid"].strip()}
if checked:
    print(f"hand check: {sum(checked.values())}/{len(checked)} negations valid "
          + ", ".join(f"{s} {sum(v for i, v in checked.items() if y[i] == c)}/{sum(y[i] == c for i in checked)}"
                      for c, s in enumerate(SHORT)) + "\n")


def directional(po, pn, idx):
    """The three directional checks on the tweets in idx; returns a dict of rates."""
    out = {}
    for c, s in ((0, "neg"), (2, "pos")):
        i = idx[y[idx] == c]
        out[f"{s}: p({s}) drops"] = (pn[i, c] < po[i, c]).mean()
        out[f"{s}: mean change p({s})"] = (pn[i, c] - po[i, c]).mean()
        out[f"{s}: predicted {s} before"] = (po[i].argmax(1) == c).mean()
        out[f"{s}: predicted {s} after"] = (pn[i].argmax(1) == c).mean()
    i = idx[y[idx] == 1]
    out["neu: predicted neu before"] = (po[i].argmax(1) == 1).mean()
    out["neu: predicted neu after"] = (pn[i].argmax(1) == 1).mean()
    out["neu: predicted neg after"] = (pn[i].argmax(1) == 0).mean()
    out["neu: mean change p(neg)"] = (pn[i, 0] - po[i, 0]).mean()
    return out


results = []
rng = np.random.default_rng(0)
for name, pattern in SYSTEMS.items():
    paths = [pattern.format(s=s) for s in ("negation-original", "negation-negated")]
    if not all(os.path.exists(p) for p in paths):
        print(f"(skipping {name}: no scores yet)")
        continue
    lo, ln = (np.load(p) for p in paths)
    assert (lo["labels"] == y).all() and (ln["labels"] == y).all(), f"{name}: score files don't match the negation sets"
    po, pn = np.exp(lo["logprobs"]), np.exp(ln["logprobs"])

    row = {"system": name, **directional(po, pn, np.arange(len(y)))}
    # bootstrap 95% CIs for the three headline rates (resampling tweets within each class)
    boots = []
    for _ in range(2000):
        idx = np.concatenate([rng.choice(np.where(y == c)[0], (y == c).sum()) for c in range(3)])
        boots.append(directional(po, pn, idx))
    for k in ("neg: p(neg) drops", "pos: p(pos) drops", "neu: predicted neu after"):
        row[f"{k} CI low"] = np.percentile([b[k] for b in boots], 2.5)
        row[f"{k} CI high"] = np.percentile([b[k] for b in boots], 97.5)
    row["prediction changed"] = (po.argmax(1) != pn.argmax(1)).mean()
    if checked:
        valid = np.array([i for i, ok in checked.items() if ok])
        for k, v in directional(po, pn, valid).items():
            if "drops" in k or "after" in k:
                row[f"hand-checked valid only: {k}"] = v
    results.append(row)

    ci = lambda k: f"(95% CI {row[k + ' CI low']:.0%}-{row[k + ' CI high']:.0%})"
    print(f"=== {name} ===")
    print(f"positive tweets: p(pos) drops for {row['pos: p(pos) drops']:.0%} {ci('pos: p(pos) drops')}, "
          f"mean change {row['pos: mean change p(pos)']:+.2f}; predicted positive "
          f"{row['pos: predicted pos before']:.0%} -> {row['pos: predicted pos after']:.0%}")
    print(f"negative tweets: p(neg) drops for {row['neg: p(neg) drops']:.0%} {ci('neg: p(neg) drops')}, "
          f"mean change {row['neg: mean change p(neg)']:+.2f}; predicted negative "
          f"{row['neg: predicted neg before']:.0%} -> {row['neg: predicted neg after']:.0%}")
    print(f"neutral tweets:  predicted neutral {row['neu: predicted neu before']:.0%} -> "
          f"{row['neu: predicted neu after']:.0%} {ci('neu: predicted neu after')}; predicted negative after "
          f"{row['neu: predicted neg after']:.0%}, mean change p(neg) {row['neu: mean change p(neg)']:+.2f}")
    print()

if results:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in results)
    print("saved", OUT)
