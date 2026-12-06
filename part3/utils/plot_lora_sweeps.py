"""
Q2 figures and tables from the LoRA sweep (reads part3/results/lora_results.csv).

Writes to part3/results/figures/:
  q2_loss_by_config.png   full vs answer-only loss for every sweep config (fold 0)
  q2_data_efficiency.png  macro-F1 vs number of training tweets, with Part 1/2 and prompting references
  q2_capacity.png         macro-F1 vs trainable parameters (rank, target modules, model size; fold 0)
and part3/results/q2_tables.md (sweep table on fold 0 + 5-fold table with resources).

Run from the repo root:  python part3/utils/plot_lora_sweeps.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV = "part3/results/lora_results.csv"
OUT = "part3/results/figures"

# reference points (5-fold means), edit if your numbers differ
REFS = {"P2 LSTM": 0.656, "P1 best (logistic)": 0.616, "P3 best prompt (0-shot words)": 0.562}

BLUE, ORANGE = "#257de0", "#f47230"          # answer-only, full (tutorial) loss
GRAY, TEXT, TEXT2, GRID = "#8a8a8a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})

df = pd.read_csv(CSV)
df["n_label"] = df.n_train.map(lambda n: "all 38k" if n > 30000 else f"{n:,}")
N_ALL = df.n_train.max()
os.makedirs(OUT, exist_ok=True)


def pick(**kw):
    """Rows matching every column=value given (defaults: Qwen 0.5B, fold 0, seed 0, 1 epoch, all data)."""
    q = {"model": "qwen-0.5b-instruct", "fold": 0, "seed": 0, "epochs": 1, "n_train": N_ALL} | kw
    m = np.ones(len(df), bool)
    for k, v in q.items():
        if v is not None:
            m &= df[k].values == v
    return df[m]


def f1(**kw):
    r = pick(**kw)
    return float(r.macro_f1.iloc[0]) if len(r) else np.nan


# ---------------------------------------------------------------------------
# 1. Loss: full vs answer-only for every sweep config (dumbbell, fold 0)
# ---------------------------------------------------------------------------
configs = [  # (label, filters)
    ("r = 4, q k v o", dict(r=4, modules="qkvo")),
    ("r = 8, q k v o", dict(r=8, modules="qkvo")),
    ("r = 32, q k v o", dict(r=32, modules="qkvo")),
    ("r = 8, q v", dict(r=8, modules="qv")),
    ("r = 8, 5,000 tweets", dict(r=8, modules="qkvo", n_train=5000)),
    ("r = 8, 500 tweets", dict(r=8, modules="qkvo", n_train=500)),
]
fig, ax = plt.subplots(figsize=(7, 3.6))
for i, (label, kw) in enumerate(configs):
    full, ans = f1(loss="full (tutorial)", **kw), f1(loss="answer-only", **kw)
    ax.plot([full, ans], [i, i], color="#c9c9c9", lw=2, zorder=1, solid_capstyle="round")
    ax.scatter(full, i, s=60, color=ORANGE, edgecolor="white", lw=1.5, zorder=3)
    ax.scatter(ans, i, s=60, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
    ax.text(ans + 0.008, i, f"+{ans - full:.3f}", va="center", fontsize=9, color=TEXT2)
ax.set_yticks(range(len(configs)), [c[0] for c in configs])
ax.invert_yaxis()
ax.set_xlabel("macro-F1 (fold 0)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.scatter([], [], s=60, color=ORANGE, label="tutorial loss (every token)")
ax.scatter([], [], s=60, color=BLUE, label="answer-only loss")
ax.legend(loc="lower right", frameon=False, fontsize=9)
ax.set_title("Answer-only loss beats the tutorial loss in every configuration", loc="left", fontsize=11, color=TEXT)
fig.tight_layout()
fig.savefig(f"{OUT}/q2_loss_by_config.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 2. Data efficiency: macro-F1 vs training tweets (fold 0, r8, q k v o)
# ---------------------------------------------------------------------------
sizes = sorted(df.n_train.unique())
fig, ax = plt.subplots(figsize=(8.2, 4))
for name, y in REFS.items():
    ax.axhline(y, color=GRAY, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(1.01, y, f"{name}\n{y:.3f}", transform=ax.get_yaxis_transform(), fontsize=8.5, color=TEXT2,
            va="center", clip_on=False)
for loss, color in [("full (tutorial)", ORANGE), ("answer-only", BLUE)]:
    ys = [f1(loss=loss, r=8, modules="qkvo", n_train=n) for n in sizes]
    ax.plot(sizes, ys, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=3,
            label=f"{loss}, 1 epoch")
more = pick(loss="answer-only", r=8, modules="qkvo", n_train=None, epochs=None)
more = more[(more.epochs > 1) & (more.n_train < N_ALL)].sort_values("n_train")  # epochs on all data: see the table
ax.scatter(more.n_train, more.macro_f1, s=70, facecolor="white", edgecolor=BLUE, lw=2, zorder=4,
           label="answer-only, more epochs")
for _, r in more.iterrows():
    ax.annotate(f"{int(r.epochs)} epochs", (r.n_train, r.macro_f1), xytext=(9, 3),
                textcoords="offset points", fontsize=8.5, color=TEXT2)
ax.set_xscale("log")
ax.set_xticks(sizes, [("all 38k" if n == N_ALL else f"{n:,}") for n in sizes])
ax.minorticks_off()
ax.set_xlabel("training tweets (log scale)")
ax.set_ylabel("macro-F1 (fold 0)")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.legend(loc="lower right", frameon=False, fontsize=9)
ax.set_title("With enough update steps, 500 tweets already beat the Part 1 model", loc="left", fontsize=11,
             color=TEXT)
fig.tight_layout()
fig.savefig(f"{OUT}/q2_data_efficiency.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 3. Capacity: macro-F1 vs trainable parameters (answer-only, fold 0)
# ---------------------------------------------------------------------------
points = [  # (label, filters, marker, label offset in points)
    ("Qwen 0.5B, r4, q k v o", dict(r=4, modules="qkvo"), "o", (9, 14)),
    ("Qwen 0.5B, r8, q v", dict(r=8, modules="qv"), "o", (9, -4)),
    ("Qwen 0.5B, r8, q k v o", dict(r=8, modules="qkvo"), "o", (9, -4)),
    ("Qwen 0.5B, r32, q k v o", dict(r=32, modules="qkvo"), "o", (9, -4)),
    ("Qwen 1.5B, r8, q k v o", dict(r=8, modules="qkvo", model="qwen-1.5b-instruct"), "D", (9, -4)),
]
fig, ax = plt.subplots(figsize=(7, 4))
for label, kw, marker, offset in points:
    r = pick(loss="answer-only", **kw)
    if not len(r):
        continue
    r = r.iloc[0]
    ax.scatter(r.trainable_params, r.macro_f1, s=70 if marker == "o" else 60, marker=marker,
               color=BLUE, edgecolor="white", lw=1.5, zorder=3)
    ax.annotate(f"{label}\n{r.train_seconds:.0f} s, {r.peak_gpu_memory_gb:.2f} GB",
                (r.trainable_params, r.macro_f1), xytext=offset, textcoords="offset points",
                fontsize=8, color=TEXT2, va="top")
ax.set_xscale("log")
ax.set_xlabel("trainable parameters (log scale)")
ax.set_ylabel("macro-F1 (fold 0, answer-only loss)")
ax.grid(color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_xticks([5e5, 1e6, 2e6, 4e6], ["0.5M", "1M", "2M", "4M"])
ax.minorticks_off()
ax.set_xlim(4e5, 1.3e7)  # room for the labels on the right
lo, hi = ax.get_ylim()
ax.set_ylim(lo - 0.004, hi)  # room for the lowest label
ax.set_title("A bigger base model helps more than a bigger LoRA rank", loc="left", fontsize=11, color=TEXT)
fig.tight_layout()
fig.savefig(f"{OUT}/q2_capacity.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 4. Tables (markdown)
# ---------------------------------------------------------------------------
def model_short(m):
    return "Qwen " + m.split("-")[1].upper()


lines = ["## Q2 sweep (fold 0)", "",
         "| Model | Loss | r | Modules | Tweets | Epochs | Seed | Macro-F1 | Trainable params | Train time (s) | Peak GB |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for _, r in df[df.fold == 0].sort_values("macro_f1", ascending=False).iterrows():
    lines.append(f"| {model_short(r.model)} | {r.loss} | {r.r} | {r.modules} | {r.n_label} | {r.epochs} | {r.seed} | "
                 f"{r.macro_f1:.3f} | {r.trainable_params:,} | {r.train_seconds:.0f} | {r.peak_gpu_memory_gb:.2f} |")

five = df.groupby("run").filter(lambda g: g.fold.nunique() == 5)
agg = five.groupby("run").agg(model=("model", "first"), loss=("loss", "first"), r=("r", "first"),
                              mean=("macro_f1", "mean"), sd=("macro_f1", "std"),
                              params=("trainable_params", "first"), time=("train_seconds", "mean"),
                              mem=("peak_gpu_memory_gb", "max")).sort_values("mean", ascending=False)
lines += ["", "## Final configurations (5 folds)", "",
          "| Model | Loss | r | Macro-F1 (mean ± sd) | Trainable params | Train time per fold (s) | Peak GB |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
for _, r in agg.iterrows():
    lines.append(f"| {model_short(r.model)} | {r.loss} | {r.r} | {r['mean']:.3f} ± {r.sd:.3f} | {r.params:,} | "
                 f"{r.time:.0f} | {r.mem:.2f} |")
with open("part3/results/q2_tables.md", "w") as fh:
    fh.write("\n".join(lines) + "\n")

print(f"wrote 3 figures to {OUT}/ and part3/results/q2_tables.md")