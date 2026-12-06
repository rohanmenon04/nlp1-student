"""
Q4: build the robustness test sets in the same layout as the folds, so every classifier
(prompting, LoRA, the P1/P2 baselines) can score them unchanged:
    [{0: {"training": fold 0 training data, "validation": [(text, label), ...]}}]
"training" is fold 0's training data, used for calibration priors and few-shot examples.

Sets written to part3/data/robustness/:
    paraphrase-original.pkl   the 300 fold 0 validation tweets that were paraphrased, in paraphrases.json order
    paraphrase-dipper.pkl     their DIPPER paraphrases, in the same order (row i of one matches row i of the other)
    ood-finance.pkl           domain shift: Financial PhraseBank (Malo et al., 2014), the 2264 sentences from
                              financial news on which all annotators agreed. Already labelled negative/neutral/positive.
    negation-original.pkl     stress test: 100 fold 0 validation tweets per class (20 words or fewer, no negation yet)
    negation-negated.pkl      the same tweets with one negation inserted by part3/negation.py, in the same order.
                              Labels are the ORIGINAL gold labels: the negated tweets have no gold label of their own,
                              the test only checks the direction in which predictions move (negation_analysis.py).

Run from the repo root (after prepare_data.py and paraphrase.sh). Needs internet the first time, for the
Financial PhraseBank download (cached afterwards), so on Snellius run it once on the login node:
    python -m part3.make_robustness_sets
"""
import json
import os
import pickle
import random
import zipfile

from huggingface_hub import hf_hub_download

from part3.negation import negate

CV = "part3/data/cross_validation_sets.pkl"
PARAPHRASES = "part3/data/paraphrases/DipperParaphraser/0/paraphrases.json"
OUT = "part3/data/robustness"
LABELS = {"negative": 0, "neutral": 1, "positive": 2}  # same ids as tweet_eval


def financial_phrasebank(subset="AllAgree"):
    # the original release zip; the hub's loading script no longer works with current `datasets`
    path = hf_hub_download("takala/financial_phrasebank", "data/FinancialPhraseBank-v1.0.zip", repo_type="dataset")
    lines = zipfile.ZipFile(path).read(f"FinancialPhraseBank-v1.0/Sentences_{subset}.txt").decode("latin-1")
    items = []
    for line in lines.strip().splitlines():
        text, label = line.rsplit("@", 1)  # each line is "sentence@label"
        items.append((text.strip(), LABELS[label.strip()]))
    return items


def save(name, items, training):
    path = os.path.join(OUT, f"{name}.pkl")
    with open(path, "wb") as f:
        pickle.dump([{0: {"training": training, "validation": items}}], f)
    print(f"{name}: {len(items)} tweets -> {path}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fold0 = pickle.load(open(CV, "rb"))[0][0]
    para = json.load(open(PARAPHRASES))

    # the paraphrases must point at the right fold 0 tweets
    for x in para:
        assert fold0["validation"][x["original_order_idx"]] == (x["sentence"], x["label"]), x["original_order_idx"]

    save("paraphrase-original", [(x["sentence"], x["label"]) for x in para], fold0["training"])
    save("paraphrase-dipper", [(" ".join(x["paraphrased_sentence"].split()), x["label"]) for x in para], fold0["training"])

    # (a) domain shift
    save("ood-finance", financial_phrasebank(), fold0["training"])

    # (c) negation: short tweets, so the single negation is more likely to hit the clause carrying the sentiment
    rng, pairs = random.Random(42), []
    for label in range(3):
        candidates = [(t, negate(t), l) for t, l in fold0["validation"]
                      if l == label and len(t.split()) <= 20 and negate(t)]
        pairs += rng.sample(candidates, 100)
    save("negation-original", [(t, l) for t, _, l in pairs], fold0["training"])
    save("negation-negated", [(n, l) for _, n, l in pairs], fold0["training"])
