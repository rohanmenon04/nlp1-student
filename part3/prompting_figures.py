"""
Q1 figures for the blog, from part3/results/prompt_sweep.csv (dev set: 2000 tweets from fold 0's training data):
    part3/results/figures/q1_letter_bias.png   which answer letter the model picks, for all 6 orders of the options
    part3/results/figures/q1_few_shot.png      macro-F1 vs number of examples (5 random draws each), and vs their order
Same style and validated colours as the Q4 figures (robustness_figures.py).

Run from the repo root:
    python -m part3.prompting_figures
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from part3.robustness_figures import C1, C2, C3, GRID, INK, INK2, OUT  # also applies the shared style

NAMES = {"neg": "Negative", "neu": "Neutral", "pos": "Positive"}
d = pd.read_csv("part3/results/prompt_sweep.csv")
d = d[d.model == "qwen-0.5b-instruct"]


# ---------------------------------------------------------------- letter bias
def fig_letter_bias():
    rows = d[(d.experiment == "instructions") & (d.variant == "base")]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    for i, (_, r) in enumerate(rows.iterrows()):
        order = r.label_order.split(",")  # order[j] is the label behind letter A/B/C
        shares = [r[f"raw_pred_{lab}"] for lab in order]
        left = 0.0
        for j, (letter, lab, s, c) in enumerate(zip("ABC", order, shares, (C1, C2, C3))):
            # a 2px white edge separates neighbouring segments
            ax.barh(i, s, left=left, height=0.62, color=c, edgecolor="white", linewidth=2,
                    label=f"answered {letter}" if i == 0 else None)
            if s > 0.12:
                ax.text(left + s / 2, i, f"{letter} = {NAMES[lab]}   {s:.0%}", ha="center", va="center",
                        fontsize=8.5, color="white", fontweight="bold")
            left += s
        ax.text(1.01, i, f"macro-F1 {r.raw_f1:.2f}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(rows)), [", ".join(f"{l}={NAMES[x][:3]}" for l, x in zip("ABC", o.split(",")))
                                     for o in rows.label_order])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("share of the 2000 dev tweets answered with each letter")
    ax.set_ylabel("order of the options in the prompt", color=INK2)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    fig.suptitle("Q1 Letter answers (A/B/C): the model picks B, whatever B means", x=0.01, ha="left",
                 fontweight="bold", fontsize=11, color=INK)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=8.5, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.07, 0.93, 1))
    fig.savefig(f"{OUT}/q1_letter_bias.png", dpi=200)


# ---------------------------------------------------------------- few-shot examples
def fig_few_shot():
    zero = {v: d[(d.experiment == "instructions") & (d.variant == v) & (d.label_order.isin(["neg,neu,pos", "-"]))].raw_f1.iloc[0]
            for v in ("base", "words")}
    fmt = {"base": ("letters (A/B/C)", C1, "o"), "words": ("label words", C2, "s")}
    jitter = {"base": -0.12, "words": 0.12}
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, gridspec_kw={"width_ratios": [1.6, 1]})

    # left: number of examples per class, 5 random draws each
    ks = [0, 1, 2, 4, 8]
    for v, (name, c, m) in fmt.items():
        demos = d[(d.experiment == "demos") & (d.variant == v)]
        means = [zero[v]] + [demos[demos.k == k].raw_f1.mean() for k in ks[1:]]
        ax.plot(range(len(ks)), means, color=c, lw=2, zorder=2)
        ax.scatter(range(len(ks)), means, s=70, color=c, marker=m, zorder=4, label=f"{name}: mean of 5 draws")
        for x, k in enumerate(ks[1:], start=1):
            vals = demos[demos.k == k].raw_f1
            ax.scatter(np.full(len(vals), x + jitter[v]), vals, s=26, facecolors="white", edgecolors=c,
                       linewidths=1.5, marker=m, zorder=3, label=f"{name}: one random draw" if k == 1 else None)
        ax.annotate(f"{zero[v]:.2f}", (0, zero[v]), xytext=(-10, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(ks)), [f"{k}\n({3 * k} total)" if k else "0\n(0-shot)" for k in ks])
    ax.set_xlim(-0.6, len(ks) - 0.5)
    ax.set_xlabel("examples per class in the prompt")
    ax.set_ylabel("macro-F1 (dev set)")
    ax.set_title("Number and choice of examples", loc="left", fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)

    # right: the same 3 examples (1 per class) in all 6 orders, for 3 random draws
    order = d[d.experiment == "demo-order"]
    for v, (name, c, m) in fmt.items():
        for s in range(3):
            vals = order[(order.variant == v) & (order.demo_seed.astype(str) == str(s))].raw_f1
            x = s + jitter[v] * 1.6
            ax2.plot([x, x], [vals.min(), vals.max()], color=c, lw=2, zorder=2)
            ax2.scatter(np.full(len(vals), x), vals, s=26, facecolors="white", edgecolors=c, linewidths=1.5,
                        marker=m, zorder=3)
            below = v == "base"  # letters: label under the group; words: above it
            ax2.annotate(f"range {vals.max() - vals.min():.2f}", (x, vals.min() if below else vals.max()),
                         xytext=(0, -6 if below else 6), textcoords="offset points", ha="center",
                         va="top" if below else "bottom", fontsize=8, color=INK2)
    ax2.set_xticks(range(3), [f"draw {s + 1}" for s in range(3)])
    ax2.set_xlim(-0.6, 2.6)
    ax2.set_xlabel("3 random examples (1 per class);\neach dot is one of their 6 orders")
    ax2.set_title("Order of the examples", loc="left", fontsize=10)
    ax2.grid(axis="y", color=GRID, lw=0.8)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="y", labelleft=True)

    ax.set_ylim(0.05, 0.62)
    fig.suptitle("Q1 Few-shot examples (Qwen2.5-0.5B-Instruct): no gain, and letters are far less stable",
                 x=0.01, ha="left", fontweight="bold", fontsize=11, color=INK)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=8.5, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{OUT}/q1_few_shot.png", dpi=200)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_letter_bias()
    fig_few_shot()
    print("saved q1_letter_bias.png, q1_few_shot.png to", OUT)
