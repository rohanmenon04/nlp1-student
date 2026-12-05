"""
Label scoring + contextual calibration (Zhao et al., 2021, "Calibrate Before Use").

Instead of letting the model generate text, we read the probabilities of the
letters A/B/C at the answer position, then divide out the model's bias, which we
estimate with content-free inputs ("N/A", "", "[MASK]"):

    p_cal(k | x)  ∝  p(k | x) / p(k | content-free)

Run from the repo root:
    python part3/utils/calibrate.py --limit 1000                 # quick test
    python part3/utils/calibrate.py                              # all 5 folds, 0-shot
    python part3/utils/calibrate.py --instruction_type few-shot
"""
import argparse
import os
import pickle
import random
import sys

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import INSTRUCTION, LABELS, LETTERS, format_input  # noqa: E402

MODELS = {
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
}
CONTENT_FREE = ["N/A", "", "[MASK]"]

p = argparse.ArgumentParser()
p.add_argument("--model_name", default="qwen-0.5b-instruct", choices=list(MODELS))
p.add_argument("--instruction_type", default="0-shot", choices=["0-shot", "few-shot"])
p.add_argument("--num_examples_per_class", type=int, default=1)
p.add_argument("--input_path", default="part3/data/cross_validation_sets.pkl")
p.add_argument("--output_path", default="part3/predictions")
p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--limit", type=int, default=None, help="only score the first N tweets per fold")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--n_prior", type=int, default=1000, help="unlabelled training tweets used to estimate the batch prior")
args = p.parse_args()
random.seed(args.seed)

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODELS[args.model_name], padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODELS[args.model_name],
    dtype=torch.bfloat16 if device == "cuda" else torch.float32,
).to(device).eval()

# token id of each answer letter; must be a single token for this to work
letter_ids = [tok.encode(l, add_special_tokens=False) for l in LETTERS]
assert all(len(i) == 1 for i in letter_ids), f"multi-token letters: {letter_ids}"
letter_ids = [i[0] for i in letter_ids]


def build_prompt(instruction, text):
    msgs = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": format_input(text)},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def letter_logprobs(instruction, texts):
    """log p(letter | prompt), renormalised over A/B/C. Shape [N, 3]."""
    out = []
    for i in range(0, len(texts), args.batch_size):
        enc = tok(
            [build_prompt(instruction, t) for t in texts[i : i + args.batch_size]],
            return_tensors="pt", padding=True, add_special_tokens=False,
        ).to(device)
        # Only compute what we need: the last position's hidden state, projected onto the
        # 3 letter rows of the output layer. The full model(**enc).logits would be
        # batch x seq_len x 151k vocab, which is what ran out of GPU memory.
        h = model.model(**enc).last_hidden_state[:, -1, :]          # [B, hidden]
        logits = (h @ model.lm_head.weight[letter_ids].T).float()    # [B, 3]
        out.append(torch.log_softmax(logits, -1).cpu())
    return torch.cat(out).numpy()


sets = pickle.load(open(args.input_path, "rb"))[0]
os.makedirs(args.output_path, exist_ok=True)
scores = {"raw": [], "calibrated": [], "batch-cal": [], "auc": []}

for fold, data in sets.items():
    eval_key = next(k for k in data if k != "training")
    instruction = INSTRUCTION
    if args.instruction_type == "few-shot":
        examples = []
        for label in range(len(LABELS)):
            examples += random.sample([x for x in data["training"] if x[1] == label], args.num_examples_per_class)
        random.shuffle(examples)
        instruction += "\nHere are some examples of inputs and outputs:\n" + "\n".join(
            f"{format_input(t)} {LETTERS[l]}" for t, l in examples
        )

    items = list(data[eval_key])[: args.limit]
    texts = [t for t, _ in items]
    y = np.array([l for _, l in items])

    lp = letter_logprobs(instruction, texts)
    p_raw = np.exp(lp)

    # the bias is prompt-specific, so estimate it per fold (few-shot demos differ per fold)
    # (1) content-free calibration: bias = prediction on "N/A"-style inputs (Zhao et al., 2021)
    prior = np.exp(letter_logprobs(instruction, CONTENT_FREE)).mean(0)
    p_cal = p_raw / prior
    p_cal /= p_cal.sum(1, keepdims=True)

    # (2) batch calibration: bias = average prediction on real tweets (Zhou et al., 2023).
    # Estimated on unlabelled TRAINING tweets of this fold, so the evaluation tweets are never used.
    rng = random.Random(args.seed + fold)
    prior_texts = [t for t, _ in rng.sample(list(data["training"]), args.n_prior)]
    batch_prior = np.exp(letter_logprobs(instruction, prior_texts)).mean(0)
    p_batch = p_raw / batch_prior
    p_batch /= p_batch.sum(1, keepdims=True)

    print(f"\n===== fold {fold} (eval split: '{eval_key}', n={len(y)}) =====")
    print("content-free prior A/B/C:", prior.round(3), "  batch prior A/B/C:", batch_prior.round(3))
    for name, probs in [("raw", p_raw), ("calibrated", p_cal), ("batch-cal", p_batch)]:
        pred = probs.argmax(1)
        f1 = f1_score(y, pred, labels=[0, 1, 2], average="macro")
        scores[name].append(f1)
        dist = np.bincount(pred, minlength=3) / len(pred)
        print(f"{name:>10}: macro-F1 = {f1:.3f}   predicted neg/neu/pos = {dist.round(3)}")
    print("batch-cal confusion (rows = gold neg/neu/pos):")
    print(confusion_matrix(y, p_batch.argmax(1), labels=[0, 1, 2]))
    auc = [roc_auc_score(y == k, p_raw[:, k]) for k in range(3)]
    scores["auc"].append(auc)
    print("AUC neg/neu/pos (bias-free signal check):", np.round(auc, 3))

    np.savez(
        os.path.join(args.output_path, f"{args.model_name}_{args.instruction_type}_scored_{fold}.npz"),
        logprobs=lp, prior=prior, batch_prior=batch_prior, labels=y,
    )

print("\n===== mean ± sd over folds =====")
for name in ["raw", "calibrated", "batch-cal"]:
    v = scores[name]
    print(f"{name:>10}: macro-F1 = {np.mean(v):.3f} ± {np.std(v):.3f}")
auc = np.array(scores["auc"])
print(f"{'AUC':>10}: neg/neu/pos = {auc.mean(0).round(3)} ± {auc.std(0).round(3)}")