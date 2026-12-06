"""
Part 3, Q3: compare the LLM approaches with each other and with projects 1 and 2.

Reads only results that are already saved (no GPU needed):
  part1/cv_results.pkl, part2/*.pkl           -> per-fold macro-F1 of the old systems
  part3/predictions/...                    -> 0-shot / few-shot predictions (5 folds)
  part3/results/lora_results.csv              -> LoRA per-fold macro-F1 + resources
  part3/predictions/sampling/*              -> sampling settings (dev set, fold 0)

Every system uses the same 5 folds, so all comparisons are paired (correlated t-test, ROPE 0.005).

Run from the repo root:  python -m part3.compare
"""
import glob
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from part1.analysis import BenavoliCorrelatedT

OUT = os.environ.get("OUT", "part3/results")
ROPE = 0.005
K = 5
LETTER = {"A": 0, "B": 1, "C": 2}  # letter prompt lists labels as neg, neu, pos


def macro_f1(y, pred):
    return f1_score(y, pred, labels=[0, 1, 2], average="macro")


# ---------- old systems (part 1, 2)
def old_systems():
    p1 = pickle.load(open("part1/cv_results.pkl", "rb"))
    pool = pickle.load(open("part2/pool_results.pkl", "rb"))
    tune = pickle.load(open("part2/pool_tuning_results.pkl", "rb"))
    rnn = pickle.load(open("part2/rnn_results.pkl", "rb"))["cv"]
    return {
        "P1 BoW + logistic": p1[("bow", "logistic")]["f1"],
        "P2 pool 50-d (trainable)": pool[("twitter", "trainable-mean")]["f1"],
        "P2 pool 100-d (trainable)": tune[("twitter100", "trainable-mean")]["f1"],
        "P2 LSTM (trainable)": rnn[("twitter", "lstm-trainable-h50")]["f1"],
    }


# ------- prompting (part 3, Q1)
def from_logprobs(pattern, calibrate):
    """Per-fold macro-F1 from saved label log-probs; calibration subtracts the label prior."""
    out = []
    for k in range(K):
        d = np.load(pattern.format(k=k))
        lp = d["logprobs"] - (np.log(d[calibrate]) if calibrate else 0)
        out.append(macro_f1(d["labels"], lp.argmax(1)))
    return np.array(out)


def from_json(pattern):
    out = []
    for k in range(K):
        d = json.load(open(pattern.format(k=k))).values()
        out.append(macro_f1([x["label"] for x in d], [x["predicted_label"] for x in d]))
    return np.array(out)


def prompt_systems():
    pr = "part3/predictions"
    return {
        "P3 0-shot letters": from_logprobs(f"{pr}/qwen-0.5b-instruct_0-shot_scored_{{k}}.npz", False),
        "P3 0-shot letters, content-free cal.": from_logprobs(f"{pr}/qwen-0.5b-instruct_0-shot_scored_{{k}}.npz", "prior"),
        "P3 0-shot letters, batch cal.": from_logprobs(f"{pr}/qwen-0.5b-instruct_0-shot_scored_{{k}}.npz", "batch_prior"),
        "P3 0-shot words": from_logprobs(f"{pr}/prompt_sweep/qwen-0.5b-instruct_words_neg-neu-pos_k0_seed0_{{k}}.npz", False),
        "P3 0-shot words, calibrated": from_logprobs(f"{pr}/prompt_sweep/qwen-0.5b-instruct_words_neg-neu-pos_k0_seed0_{{k}}.npz", "prior"),
        "P3 4-shot words": from_logprobs(f"{pr}/prompt_sweep/qwen-0.5b-instruct_words_neg-neu-pos_k4_seed0_{{k}}.npz", False),
        "P3 few-shot letters": from_json(f"{pr}/qwen-0.5b-instruct_few-shot_{{k}}.json"),
    }


# ------------- LoRA (part 3, Q2)
LORA = {
    "P3 LoRA 0.5B r8 (answer-only)": "qwen-0.5b-instruct_r8_a16_qkvo_lr0.0002_nall_seed0_ans",
    "P3 LoRA 0.5B r8 (full loss)": "qwen-0.5b-instruct_r8_a16_qkvo_lr0.0002_nall_seed0_full",
    "P3 LoRA 0.5B r32 (answer-only)": "qwen-0.5b-instruct_r32_a64_qkvo_lr0.0002_nall_seed0_ans",
    "P3 LoRA 1.5B r8 (answer-only)": "qwen-1.5b-instruct_r8_a16_qkvo_lr0.0002_nall_seed0_ans",
}


def lora_systems(df):
    out = {}
    for name, run in LORA.items():
        r = df[df.run == run].sort_values("fold")
        if len(r) == K:  # only runs that finished all 5 folds
            out[name] = r.macro_f1.to_numpy()
    return out


def resources(df):
    rows = []
    for name, run in LORA.items():
        r = df[df.run == run]
        if len(r):
            rows.append({"system": name, "folds": len(r),
                         "trainable params": int(r.trainable_params.iloc[0]),
                         "trainable %": r.trainable_percent.iloc[0],
                         "train min / fold": round(r.train_seconds.mean() / 60, 1),
                         "peak GPU GB": r.peak_gpu_memory_gb.max(), "gpu": r.gpu.iloc[0]})
    return pd.DataFrame(rows)


# ------------------ sampling (Q1, dev set)
def sampling_table():
    rows = []
    for f in sorted(glob.glob("part3/predictions/sampling/*/*.json")):
        d = list(json.load(open(f)).values())
        y = [x["label"] for x in d]
        row = {"setting": f.split("/")[-2], "n": len(d),
               "F1 (predicted_label)": macro_f1(y, [x["predicted_label"] for x in d])}
        if "samples" in d[0]:
            one = [LETTER.get(x["samples"][0].strip()[:1], -1) for x in d]  # a single sampled answer
            row["F1 (one sample)"] = macro_f1(y, one)
            row["invalid answers"] = np.mean([o == -1 for o in one])
            row["samples agree"] = np.mean([len(set(x["samples"])) == 1 for x in d])
        rows.append(row)
    return pd.DataFrame(rows).round(3)


# ------------- comparisons
def compare(systems, pairs):
    rows = []
    for a, b in pairs:
        if a in systems and b in systems:
            p_a, p_rope, p_b = BenavoliCorrelatedT(systems[a], systems[b], names=[a, b]).probs(ROPE)
            rows.append({"A": a, "B": b, "F1 A": systems[a].mean(), "F1 B": systems[b].mean(),
                         "B - A": systems[b].mean() - systems[a].mean(),
                         "P(A better)": p_a, "P(tie)": p_rope, "P(B better)": p_b})
    return pd.DataFrame(rows).round(3)


def plot(systems, path):
    names = sorted(systems, key=lambda n: systems[n].mean())
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(names) + 1))
    for i, n in enumerate(names):
        colour = {"P1": "#888888", "P2": "#4c78a8", "P3": "#e45756"}[n[:2]]
        ax.scatter(systems[n], [i] * K, s=14, color=colour, alpha=0.6)
        ax.plot(systems[n].mean(), i, "|", color=colour, ms=16, mew=2.5)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("macro-F1 (dots: 5 folds, bar: mean)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    lora_df = pd.read_csv("part3/results/lora_results.csv")
    systems = {**old_systems(), **prompt_systems(), **lora_systems(lora_df)}

    table = pd.DataFrame({"mean F1": {n: f.mean() for n, f in systems.items()},
                          "fold sd": {n: f.std(ddof=1) for n, f in systems.items()}}).round(3)
    print("=== all systems, 5 folds ===")
    print(table.sort_values("mean F1", ascending=False).to_string())

    best_old = "P2 LSTM (trainable)"
    lora = "P3 LoRA 0.5B r8 (answer-only)"
    pairs = [
        # within project 3
        ("P3 0-shot letters", "P3 0-shot letters, batch cal."),
        ("P3 0-shot letters, batch cal.", "P3 0-shot words"),
        ("P3 0-shot letters", "P3 few-shot letters"),
        ("P3 0-shot words", "P3 4-shot words"),
        ("P3 0-shot words", lora),
        ("P1 BoW + logistic", "P3 4-shot words"),
        ("P3 LoRA 0.5B r8 (full loss)", lora),
        (lora, "P3 LoRA 0.5B r32 (answer-only)"),
        (lora, "P3 LoRA 1.5B r8 (answer-only)"),
        # against projects 1 and 2
        ("P1 BoW + logistic", "P3 0-shot words"),
        ("P1 BoW + logistic", lora),
        (best_old, "P3 0-shot words"),
        (best_old, lora),
        (best_old, "P3 LoRA 1.5B r8 (answer-only)"),
    ]
    comp = compare(systems, pairs)
    print("\n=== Bayesian comparisons (correlated t, ROPE 0.005) ===")
    print(comp.to_string(index=False))

    res = resources(lora_df)
    print("\n=== LoRA resources ===")
    print(res.to_string(index=False))

    samp = sampling_table()
    print("\n=== sampling settings (0-shot letters, dev set, fold 0) ===")
    print(samp.to_string(index=False))

    table.to_csv(f"{OUT}/compare_systems.csv")
    comp.to_csv(f"{OUT}/compare_bayes.csv", index=False)
    res.to_csv(f"{OUT}/compare_resources.csv", index=False)
    samp.to_csv(f"{OUT}/sampling_summary.csv", index=False)
    plot(systems, f"{OUT}/compare_systems.png")
    print(f"\nsaved tables and compare_systems.png to {OUT}/")