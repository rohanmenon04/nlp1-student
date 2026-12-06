"""
Evaluate trained LoRA adapters on a validation fold by scoring the answer letters.

For every run folder (one per configuration, as written by fine_tuning.py) this loads
the base model + that run's adapter, reads p(A), p(B), p(C) at the answer position for
every validation tweet, and reports macro-F1 next to the resources logged in training.

Same prompt as fine_tuning.py and calibrate.py (system = INSTRUCTION, user = format_input),
so all three are directly comparable.

Run from the repo root:
    python part3/utils/evaluate_lora.py --fold 0                          # every run in part3/lora-models
    python part3/utils/evaluate_lora.py --fold 0 --runs part3/lora-models/*_ans
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np
import torch
from peft import PeftModel
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import INSTRUCTION, LETTERS, format_input  # noqa: E402

MODELS = {  # same as fine_tuning.py
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen-3b-instruct": "Qwen/Qwen2.5-3B-Instruct",
    "llama-1b-instruct": "meta-llama/Llama-3.2-1B-Instruct",
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
}

p = argparse.ArgumentParser()
p.add_argument("--fold", type=int, default=0)
p.add_argument("--runs", nargs="+", default=None, help="run folders (default: every folder in --models_dir)")
p.add_argument("--models_dir", default="part3/lora-models")
p.add_argument("--input_path", default="part3/data/cross_validation_sets.pkl")
p.add_argument("--batch_size", type=int, default=64)
p.add_argument("--limit", type=int, default=None, help="only the first N validation tweets (quick test)")
p.add_argument("--overwrite", action="store_true", help="re-evaluate runs that already have results")
p.add_argument("--tag", default=None, help="another test set (with --input_path), e.g. paraphrase-dipper: results go to "
                                           "eval_<tag>.json / eval_probs_<tag>.npz, so the fold results are never overwritten")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

data = pickle.load(open(args.input_path, "rb"))[0][args.fold]["validation"][: args.limit]
texts = [t for t, _ in data]
y = np.array([l for _, l in data])

runs = sorted(args.runs or glob.glob(os.path.join(args.models_dir, "*")))
rows = []

for run in runs:
    fold_dirs = glob.glob(os.path.join(run, f"*-fold-{args.fold}"))
    if not fold_dirs:
        continue
    fold_dir = fold_dirs[0]
    meta = json.load(open(os.path.join(fold_dir, "meta_data.json")))
    suffix = f"_{args.tag}" if args.tag else ""
    out_json = os.path.join(fold_dir, f"eval{suffix}.json")

    if os.path.exists(out_json) and not args.overwrite:
        result = json.load(open(out_json))
    else:
        mid = MODELS[meta["model_name"]]
        tok = AutoTokenizer.from_pretrained(mid, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        letter_ids = [tok.encode(l, add_special_tokens=False) for l in LETTERS]
        assert all(len(i) == 1 for i in letter_ids), f"multi-token letters: {letter_ids}"
        letter_ids = [i[0] for i in letter_ids]

        # fresh base model per run, so adapters never stack on top of each other
        base = AutoModelForCausalLM.from_pretrained(mid, dtype=dtype)
        model = PeftModel.from_pretrained(base, os.path.join(fold_dir, "lora-adapter")).to(device).eval()

        def prompt(text):
            msgs = [{"role": "system", "content": INSTRUCTION},
                    {"role": "user", "content": format_input(text)}]
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        logprobs = []
        with torch.no_grad():
            for i in range(0, len(texts), args.batch_size):
                enc = tok([prompt(t) for t in texts[i : i + args.batch_size]],
                          return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                # logits_to_keep=1: only the last position, i.e. the answer slot (saves memory)
                logits = model(**enc, logits_to_keep=1).logits[:, -1, letter_ids].float()
                logprobs.append(torch.log_softmax(logits, -1).cpu())
        logprobs = torch.cat(logprobs).numpy()
        pred = logprobs.argmax(1)

        result = {
            "fold": args.fold,
            "n": int(len(y)),
            "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro")),
            "accuracy": float(accuracy_score(y, pred)),
            "pred_distribution": (np.bincount(pred, minlength=3) / len(pred)).round(3).tolist(),
            "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
        }
        np.savez(os.path.join(fold_dir, f"eval_probs{suffix}.npz"), logprobs=logprobs, labels=y)
        if args.limit is None:  # don't cache quick tests
            json.dump(result, open(out_json, "w"), indent=2)
        del model, base
        if device == "cuda":
            torch.cuda.empty_cache()

    res = meta.get("resources", {})
    rows.append({
        "run": os.path.basename(run.rstrip("/")),
        "macro_f1": result["macro_f1"],
        "acc": result["accuracy"],
        "pred neg/neu/pos": result["pred_distribution"],
        "trainable": res.get("trainable_params"),
        "train_s": res.get("train_seconds"),
        "peak_GB": res.get("peak_gpu_memory_gb"),
    })
    print(f"{rows[-1]['run']}: macro-F1 {result['macro_f1']:.3f}  acc {result['accuracy']:.3f}  "
          f"pred {result['pred_distribution']}")

print(f"\n===== fold {args.fold}, n={len(y)} =====")
print(f"{'run':<62} {'F1':>6} {'acc':>6} {'trainable':>10} {'train_s':>8} {'peak_GB':>8}")
for r in sorted(rows, key=lambda r: -r["macro_f1"]):
    print(f"{r['run']:<62} {r['macro_f1']:>6.3f} {r['acc']:>6.3f} {r['trainable'] or 0:>10,} "
          f"{r['train_s'] or 0:>8.0f} {r['peak_GB'] or 0:>8.2f}")