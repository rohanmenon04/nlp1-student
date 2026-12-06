"""
Q1: how do the instruction, the label order, the answer format and the few-shot examples
affect prompting?

Like calibrate.py, this reads the model's probability for each answer instead of generating
text, and reports macro-F1 both raw and batch-calibrated (dividing out the model's average
prediction on unlabelled training tweets).

Variants are compared on a dev set of 2000 tweets from fold 0's training data
(part3/data/dev_set.pkl, made by prepare_data.py), so the validation folds are only used for
the final runs of the configs we pick.

Run from the repo root:
    python part3/utils/prompt_sweep.py --experiment instructions             # wordings, label orders, answer format
    python part3/utils/prompt_sweep.py --experiment demos                    # number, choice and order of examples
    python part3/utils/prompt_sweep.py --experiment final --variant base --k 0   # one config on all 5 folds
    python part3/utils/prompt_sweep.py --experiment final --variant words --k 0 \
        --cv_path part3/data/robustness/paraphrase-dipper.pkl --tag paraphrase-dipper   # Q4 test sets
Every config adds a row to part3/results/prompt_sweep.csv.
"""
import argparse
import csv
import itertools
import os
import pickle
import random
import sys
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import INSTRUCTION, format_input  # noqa: E402

MODELS = {
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "llama-1b-instruct": "meta-llama/Llama-3.2-1B-Instruct",
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
}
SHORT = ["neg", "neu", "pos"]
NAMES = ["Negative", "Neutral", "Positive"]
VARIANTS = ["base", "define-neutral", "minimal", "user-turn", "words"]
FIELDS = ["experiment", "model", "split", "fold", "variant", "label_order", "k", "demo_seed", "demo_order", "n",
          "raw_f1", "cal_f1", "raw_acc", "cal_acc",
          "raw_pred_neg", "raw_pred_neu", "raw_pred_pos", "cal_pred_neg", "cal_pred_neu", "cal_pred_pos",
          "prior_neg", "prior_neu", "prior_pos", "seconds"]

p = argparse.ArgumentParser()
p.add_argument("--experiment", required=True, choices=["instructions", "demos", "final"])
p.add_argument("--model_name", default="qwen-0.5b-instruct", choices=list(MODELS))
p.add_argument("--variant", default="base", choices=VARIANTS, help="instruction for demos/final")
p.add_argument("--label_order", default="neg,neu,pos", help="labels behind (A),(B),(C), for demos/final")
p.add_argument("--k", type=int, default=0, help="examples per class, for final")
p.add_argument("--demo_seed", type=int, default=0, help="which random examples, for final")
p.add_argument("--dev_path", default="part3/data/dev_set.pkl")
p.add_argument("--cv_path", default="part3/data/cross_validation_sets.pkl")
p.add_argument("--results", default="part3/results/prompt_sweep.csv")
p.add_argument("--scores_dir", default="part3/predictions/prompt_sweep", help="final runs save per-tweet probabilities here")
p.add_argument("--n_prior", type=int, default=1000, help="unlabelled training tweets used for batch calibration")
p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--limit", type=int, default=None, help="only score the first N tweets (quick tests)")
p.add_argument("--tag", default=None, help="final on another test set (with --cv_path): label for the CSV and the saved scores, "
                                           "e.g. paraphrase-dipper")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODELS[args.model_name], padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODELS[args.model_name], dtype=torch.bfloat16 if device == "cuda" else torch.float32,
).to(device).eval()


def make_instruction(variant, order):
    """The instruction, and the answer string(s) the model can give for each label (indexed by label id).
    order[i] is the label shown as option i, so (0, 1, 2) means (A) Negative, (B) Neutral, (C) Positive."""
    letter = {label: "ABC"[pos] for pos, label in enumerate(order)}
    opts = ", ".join(f"({'ABC'[pos]}) {NAMES[label]}" for pos, label in enumerate(order))
    base = (f"You are a bot that predicts the sentiment of a tweet. The options are: {opts}. "
            "Just respond with the letter of the sentiment (A/B/C).")
    answers = [[letter[i]] for i in range(3)]
    if variant in ("base", "user-turn"):
        text = base
    elif variant == "define-neutral":
        text = base + f" Only choose ({letter[1]}) Neutral if the tweet expresses no positive or negative opinion."
    elif variant == "minimal":
        text = f"Sentiment of the tweet? {opts}. Answer A, B or C."
    elif variant == "words":
        text = ("You are a bot that predicts the sentiment of a tweet. "
                "Just respond with one word: negative, neutral or positive.")
        answers = [[w, w.capitalize()] for w in ("negative", "neutral", "positive")]
    return text, answers


assert make_instruction("base", (0, 1, 2))[0] == INSTRUCTION, "base must match the prompt used for generation and LoRA"


def answer_ids(answers):
    """First token of each answer string. A label's probability is the sum over its strings."""
    ids = [sorted({tok.encode(a, add_special_tokens=False)[0] for a in options}) for options in answers]
    flat = [i for x in ids for i in x]
    assert len(flat) == len(set(flat)), f"two labels share a first token: {answers}"
    return ids


def prompt_fn(variant, instruction):
    def make(text):
        if variant == "user-turn":
            msgs = [{"role": "user", "content": f"{instruction}\n\n{format_input(text)}"}]
        else:
            msgs = [{"role": "system", "content": instruction}, {"role": "user", "content": format_input(text)}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return make


@torch.no_grad()
def label_logprobs(make_prompt, texts, ids_per_label):
    """log p(label | prompt), renormalised over the 3 labels. Shape [N, 3]."""
    flat = [i for ids in ids_per_label for i in ids]
    W = model.lm_head.weight[flat]
    out = []
    for i in range(0, len(texts), args.batch_size):
        enc = tok([make_prompt(t) for t in texts[i:i + args.batch_size]],
                  return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        # only the last position, projected onto the answer tokens (the full vocab logits run out of memory)
        h = model.model(**enc).last_hidden_state[:, -1, :]
        logits = (h @ W.T).float()
        per_label, j = [], 0
        for ids in ids_per_label:
            per_label.append(torch.logsumexp(logits[:, j:j + len(ids)], -1))
            j += len(ids)
        out.append(torch.log_softmax(torch.stack(per_label, -1), -1).cpu())
    return torch.cat(out).numpy()


def pick_demos(pool, k, seed):
    rng = random.Random(seed)
    demos = []
    for label in range(3):
        demos += rng.sample([x for x in pool if x[1] == label], k)
    rng.shuffle(demos)
    return demos


def with_demos(instruction, demos, answers):
    if not demos:
        return instruction
    return instruction + "\nHere are some examples of inputs and outputs:\n" + "\n".join(
        f"{format_input(t)} {answers[l][0]}" for t, l in demos)


def demo_order(demos):
    return "-".join(SHORT[l] for _, l in demos) if demos else "-"


def order_name(order):
    return ",".join(SHORT[i] for i in order)


def run(cfg, variant, instruction, answers, items, prior_texts):
    t0 = time.time()
    make, ids = prompt_fn(variant, instruction), answer_ids(answers)
    texts, y = [t for t, _ in items], np.array([l for _, l in items])
    lp = label_logprobs(make, texts, ids)
    prior = np.exp(label_logprobs(make, prior_texts, ids)).mean(0)
    p_raw = np.exp(lp)
    p_cal = p_raw / prior
    p_cal /= p_cal.sum(1, keepdims=True)

    row = dict(cfg, model=args.model_name, variant=variant, n=len(y))
    for name, probs in (("raw", p_raw), ("cal", p_cal)):
        pred = probs.argmax(1)
        row[f"{name}_f1"] = round(f1_score(y, pred, labels=[0, 1, 2], average="macro"), 4)
        row[f"{name}_acc"] = round(accuracy_score(y, pred), 4)
        for s, v in zip(SHORT, np.bincount(pred, minlength=3) / len(pred)):
            row[f"{name}_pred_{s}"] = round(v, 3)
    for s, v in zip(SHORT, prior):
        row[f"prior_{s}"] = round(v, 3)
    row["seconds"] = round(time.time() - t0, 1)

    os.makedirs(os.path.dirname(args.results), exist_ok=True)
    new = not os.path.exists(args.results) or os.path.getsize(args.results) == 0
    with open(args.results, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"{variant:>14} order={row['label_order']:<12} k={row['k']} seed={row['demo_seed']} "
          f"raw F1 {row['raw_f1']:.3f}  cal F1 {row['cal_f1']:.3f}  "
          f"raw pred neg/neu/pos {row['raw_pred_neg']}/{row['raw_pred_neu']}/{row['raw_pred_pos']}  "
          f"({row['seconds']}s)", flush=True)
    return lp, prior, y


if args.experiment in ("instructions", "demos"):
    dev = pickle.load(open(args.dev_path, "rb"))[0][0]
    pool, items = dev["training"], list(dev["validation"])[:args.limit]
    prior_texts = [t for t, _ in random.Random(0).sample(pool, args.n_prior)]
    cfg = dict(experiment=args.experiment, split="dev", fold=0)

if args.experiment == "instructions":
    # the same wording with all 6 label orders: is the bias towards the letter B or towards "neutral"?
    configs = [("base", order) for order in itertools.permutations(range(3))]
    configs += [(v, (0, 1, 2)) for v in VARIANTS if v != "base"]
    for variant, order in configs:
        instruction, answers = make_instruction(variant, order)
        run(dict(cfg, label_order="-" if variant == "words" else order_name(order), k=0, demo_seed="-", demo_order="-"),
            variant, instruction, answers, items, prior_texts)

elif args.experiment == "demos":
    order = [SHORT.index(x) for x in args.label_order.split(",")]
    instruction, answers = make_instruction(args.variant, order)
    cfg["label_order"] = args.label_order
    # number and choice: k examples per class, 5 different random draws for each k
    for k in (1, 2, 4, 8):
        for seed in range(5):
            demos = pick_demos(pool, k, seed)
            run(dict(cfg, k=k, demo_seed=seed, demo_order=demo_order(demos)),
                args.variant, with_demos(instruction, demos, answers), answers, items, prior_texts)
    # order: the same 3 examples (1 per class) in all 6 orders, for 3 different draws
    for seed in range(3):
        for perm in itertools.permutations(pick_demos(pool, 1, seed)):
            run(dict(cfg, experiment="demo-order", k=1, demo_seed=seed, demo_order=demo_order(perm)),
                args.variant, with_demos(instruction, perm, answers), answers, items, prior_texts)

else:
    # one config on all 5 validation folds, with its per-tweet probabilities saved for the ROPE comparisons
    order = [SHORT.index(x) for x in args.label_order.split(",")]
    instruction, answers = make_instruction(args.variant, order)
    name = f"{args.model_name}_{args.variant}_{args.label_order.replace(',', '-')}_k{args.k}_seed{args.demo_seed}"
    if args.tag:  # robustness sets get their own subfolder, so they never overwrite the fold scores
        args.scores_dir = os.path.join(args.scores_dir, args.tag)
    os.makedirs(args.scores_dir, exist_ok=True)
    for fold, data in pickle.load(open(args.cv_path, "rb"))[0].items():
        pool = data["training"]
        demos = pick_demos(pool, args.k, args.demo_seed) if args.k else []
        prior_texts = [t for t, _ in random.Random(fold).sample(pool, args.n_prior)]
        cfg = dict(experiment="final", split=args.tag or "validation", fold=fold, label_order=args.label_order,
                   k=args.k, demo_seed=args.demo_seed if args.k else "-", demo_order=demo_order(demos))
        lp, prior, y = run(cfg, args.variant, with_demos(instruction, demos, answers), answers,
                           list(data["validation"])[:args.limit], prior_texts)
        np.savez(os.path.join(args.scores_dir, f"{name}_{fold}.npz"), logprobs=lp, prior=prior, labels=y)
