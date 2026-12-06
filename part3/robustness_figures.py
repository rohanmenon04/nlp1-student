"""
Q4 figures for the blog, from the saved scores (run after the three analysis scripts' inputs exist):
    part3/results/figures/q4a_domain_shift.png   macro-F1 on tweets, on finance, and on finance after calibrating
                                                 on 100 unlabelled finance sentences
    part3/results/figures/q4b_paraphrase.png     share of predictions unchanged after paraphrasing (95% CI)
    part3/results/figures/q4c_negation.png       the three directional negation checks (95% CI)
Systems are rows (named on the y-axis), so colour only encodes the condition; every condition also has its
own marker shape, and the key values are printed, so nothing relies on colour alone.

Run from the repo root:
    python -m part3.robustness_figures
"""
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score

OUT = "part3/results/figures"
PROMPT = "qwen-0.5b-instruct_words_neg-neu-pos_k0_seed0_0.npz"
SYSTEMS = {  # display name -> score file pattern ({s} = test set)
    "P1 BoW + logistic": "part3/predictions/baselines/{s}/bow-logistic_0.npz",
    "P3 0-shot prompt (0.5B)": "part3/predictions/prompt_sweep/{s}/" + PROMPT,
    "P3 LoRA 0.5B": "part3/predictions/lora/{s}/qwen-0.5b-instruct_r8_a16_qkvo_lr0.0002_nall_seed0_ans_0.npz",
    "P3 LoRA 1.5B": "part3/predictions/lora/{s}/qwen-1.5b-instruct_r8_a16_qkvo_lr0.0002_nall_seed0_ans_0.npz",
}
NAMES = list(SYSTEMS)
# validated categorical slots 1-3 (blue, orange, aqua); text stays in text inks
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
rng = np.random.default_rng(0)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
})


def load(name, s):
    d = np.load(SYSTEMS[name].format(s=s))
    return d["labels"], np.exp(d["logprobs"])


def macro_f1(y, p):
    return f1_score(y, p, labels=[0, 1, 2], average="macro")


def rows_axis(ax, n):
    ax.set_yticks(range(n), NAMES[:n] if n == len(NAMES) else None)
    ax.set_ylim(n - 0.5, -0.5)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def dot(ax, x, yrow, color, marker, label=None, ci=None, hollow=False, offset=0.0, text=True, fmt="{:.2f}"):
    """One marker (>= 8px) with an optional thin 95% CI and a value label."""
    if ci is not None:
        ax.plot(ci, [yrow + offset] * 2, color=color, lw=2, solid_capstyle="round", zorder=2)
    ax.scatter([x], [yrow + offset], s=70, marker=marker, zorder=3, label=label, linewidths=2,
               facecolors="white" if hollow else color, edgecolors=color)
    if text:
        ax.annotate(fmt.format(x), (x, yrow + offset), xytext=(0, 7), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.5, color=INK)


# ---------------------------------------------------------------- (a) domain shift
def fig_domain_shift():
    rows = {r["system"]: r for r in csv.DictReader(open("part3/results/domain_shift.csv"))}
    keys = {"P1 BoW + logistic": "P1 BoW + logistic", "P3 0-shot prompt (0.5B)": "P3 0-shot words",
            "P3 LoRA 0.5B": "P3 LoRA 0.5B r8 (answer-only)", "P3 LoRA 1.5B": "P3 LoRA 1.5B r8 (answer-only)"}
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, name in enumerate(NAMES):
        r = rows[keys[name]]
        ind, ood, cal = (float(r[k]) for k in ("F1 in domain (tweets)", "F1 out of domain (finance)", "OOD F1 target-calibrated"))
        # three markers per system, stacked a little apart so near-equal values never hide each other
        ax.annotate("", xy=(ood, i), xytext=(ind, i - 0.25),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2, shrinkA=6, shrinkB=6))
        dot(ax, ind, i, C1, "o", "tweets (in domain, fold 0)" if i == 0 else None, offset=-0.25, text=False)
        lo = float(r["OOD F1 95% CI low"])
        dot(ax, ood, i, C2, "s", "finance (out of domain), 95% CI" if i == 0 else None,
            ci=[lo, float(r["OOD F1 95% CI high"])], text=False)
        ax.annotate(f"{ood:.2f}", (lo, i), xytext=(-5, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=8.5, color=INK)
        dot(ax, cal, i, C3, "D", "finance, calibrated on 100 unlabelled finance sentences" if i == 0 else None,
            hollow=True, offset=0.25, text=False)
        if abs(cal - ood) > 0.03:
            ax.annotate(f"{cal:.2f}", (cal, i + 0.25), xytext=(9, 0), textcoords="offset points", ha="left",
                        va="center", fontsize=8.5, color=INK)
    neutral = 0.254  # always predicting "neutral" on the finance set (domain_shift_analysis.py)
    ax.axvline(neutral, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(neutral + 0.006, len(NAMES) - 0.55, "always 'neutral' on finance", color=INK2, fontsize=8.5, va="bottom")
    rows_axis(ax, len(NAMES))
    ax.set_ylim(len(NAMES) - 0.5, -0.6)
    ax.set_xlim(0.2, 0.88)
    ax.set_xlabel("macro-F1")
    fig.suptitle("Q4(a) Domain shift: tweets → financial news (Financial PhraseBank, 2264 sentences)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11, color=INK)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=8.5, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{OUT}/q4a_domain_shift.png", dpi=200)


# ---------------------------------------------------------------- (b) paraphrases
def fig_paraphrase():
    checked = [int(r["row"]) for r in csv.DictReader(open("part3/results/paraphrase_quality_check.csv"))
               if r["same_sentiment"].strip().lower() == "yes"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, name in enumerate(NAMES):
        _, po = load(name, "paraphrase-original")
        _, pp = load(name, "paraphrase-dipper")
        same = po.argmax(1) == pp.argmax(1)
        boot = same[rng.integers(0, len(same), (5000, len(same)))].mean(1)
        dot(ax, same.mean(), i, C1, "o", "all 300 paraphrases (95% CI)" if i == 0 else None,
            ci=np.percentile(boot, [2.5, 97.5]), fmt="{:.0%}", text=False)
        ax.annotate(f"{same.mean():.0%}", (same.mean(), i), xytext=(0, 8), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.5, color=INK)
        dot(ax, same[checked].mean(), i, C2, "s", f"the {len(checked)} hand-checked paraphrases that keep the sentiment"
            if i == 0 else None, hollow=True, offset=0.28, text=False)
    rows_axis(ax, len(NAMES))
    ax.set_ylim(len(NAMES) - 0.4, -0.6)
    ax.set_xlim(0.5, 1.0)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("predictions unchanged after paraphrasing (consistency; 100% = fully robust)")
    fig.suptitle("Q4(b) Paraphrase robustness: 300 fold 0 tweets paraphrased by DIPPER",
                 x=0.01, ha="left", fontweight="bold", fontsize=11, color=INK)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=8.5, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{OUT}/q4b_paraphrase.png", dpi=200)


# ---------------------------------------------------------------- (c) negation
def fig_negation():
    valid = np.array([int(r["row"]) for r in csv.DictReader(open("part3/results/negation_quality_check.csv"))
                      if r["valid"].strip().lower() == "yes"])
    checks = [  # (title, gold class, test on (p_orig, p_neg) -> bool per tweet)
        ("Positive tweets:\np(positive) goes down", 2, lambda po, pn: pn[:, 2] < po[:, 2]),
        ("Negative tweets:\np(negative) goes down", 0, lambda po, pn: pn[:, 0] < po[:, 0]),
        ("Neutral tweets:\nstill predicted neutral", 1, lambda po, pn: pn.argmax(1) == 1),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for j, (ax, (title, c, test)) in enumerate(zip(axes, checks)):
        for i, name in enumerate(NAMES):
            y, po = load(name, "negation-original")
            _, pn = load(name, "negation-negated")
            idx = np.where(y == c)[0]
            ok = test(po[idx], pn[idx])
            boot = ok[rng.integers(0, len(ok), (5000, len(ok)))].mean(1)
            dot(ax, ok.mean(), i, C1, "o", "all 100 tweets (95% CI)" if (i == 0 and j == 0) else None,
                ci=np.percentile(boot, [2.5, 97.5]), fmt="{:.0%}")
            v = np.isin(idx, valid)
            dot(ax, ok[v].mean(), i, C2, "s", "hand-checked valid negations (10-13 per class)" if (i == 0 and j == 0) else None,
                hollow=True, offset=0.25, text=False)
        rows_axis(ax, len(NAMES))
        ax.set_xlim(-0.05, 1.08)
        ax.set_xticks([0, 0.5, 1])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_title(title, loc="left", fontsize=10)
    axes[1].set_xlabel("share of tweets where the model behaves as expected (100% = ideal)")
    fig.suptitle("Q4(c) Negation stress test: one negation inserted into 300 short tweets", x=0.01, ha="left",
                 fontweight="bold", fontsize=11, color=INK)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8.5, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{OUT}/q4c_negation.png", dpi=200)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_domain_shift()
    fig_paraphrase()
    fig_negation()
    print("saved q4a_domain_shift.png, q4b_paraphrase.png, q4c_negation.png to", OUT)
