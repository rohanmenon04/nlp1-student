"""
Collect every LoRA run into one CSV, so nobody has to dig through run folders.

Reads part3/lora-models/<run>/<model>-fold-<k>/{meta_data.json, eval.json}
and writes one row per (run, fold) to part3/results/lora_results.csv.

Run from the repo root:
    python part3/utils/summarize_lora.py

Then, for example:
    import pandas as pd
    df = pd.read_csv("part3/results/lora_results.csv")
    final = df[(df.r == 8) & (df.modules == "qkvo") & (df.loss == "answer-only")
               & (df.n_train == df.n_train.max()) & (df.epochs == 1) & (df.seed == 0)]
    final.sort_values("fold").macro_f1.values      # per-fold F1, ready for the ROPE comparison
"""
import glob
import json
import os
import re

import pandas as pd

MODELS_DIR = "part3/lora-models"
OUT = "part3/results/lora_results.csv"

rows = []
for meta_path in sorted(glob.glob(os.path.join(MODELS_DIR, "*", "*-fold-*", "meta_data.json"))):
    fold_dir = os.path.dirname(meta_path)
    eval_path = os.path.join(fold_dir, "eval.json")
    if not os.path.exists(eval_path):
        continue  # trained but not evaluated yet
    meta = json.load(open(meta_path))
    ev = json.load(open(eval_path))
    lora, train, res = meta["lora_config"], meta["train_config"], meta.get("resources", {})

    # target_modules is stored as a set/list (sometimes as its string form)
    tm = lora.get("target_modules")
    tm = re.findall(r"[a-z]_proj", tm) if isinstance(tm, str) else list(tm)
    modules = "".join(sorted({m[0] for m in tm}, key="qkvo".index))

    rows.append({
        "run": os.path.basename(os.path.dirname(fold_dir)),
        "model": meta["model_name"],
        "fold": meta["fold"],
        "loss": "answer-only" if meta.get("answer_only_loss") else "full (tutorial)",
        "r": lora["r"],
        "alpha": lora["lora_alpha"],
        "modules": modules,
        "n_train": meta.get("n_train"),
        "epochs": train["num_train_epochs"],
        "learning_rate": train["learning_rate"],
        "seed": train["seed"],
        "macro_f1": round(ev["macro_f1"], 4),
        "accuracy": round(ev["accuracy"], 4),
        "pred_neg": ev["pred_distribution"][0],
        "pred_neu": ev["pred_distribution"][1],
        "pred_pos": ev["pred_distribution"][2],
        "trainable_params": res.get("trainable_params"),
        "trainable_percent": round(res.get("trainable_percent", float("nan")), 3),
        "train_seconds": round(res.get("train_seconds", float("nan")), 1),
        "peak_gpu_memory_gb": round(res.get("peak_gpu_memory_gb", float("nan")), 2),
        "gpu": res.get("gpu"),
    })

df = pd.DataFrame(rows).sort_values(["fold", "macro_f1"], ascending=[True, False])
os.makedirs(os.path.dirname(OUT), exist_ok=True)
df.to_csv(OUT, index=False)
print(f"{len(df)} rows ({df.run.nunique()} runs) -> {OUT}\n")

# 5-fold summary for every config that has all 5 folds
full = df.groupby("run").filter(lambda g: g.fold.nunique() == 5)
if len(full):
    print("Configs with all 5 folds (macro-F1 mean ± sd):")
    print(full.groupby("run").macro_f1.agg(["mean", "std", "count"]).round(4).sort_values("mean", ascending=False))