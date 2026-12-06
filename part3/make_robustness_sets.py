"""
Q4: build the robustness test sets in the same layout as the folds, so every classifier
(prompting, LoRA, the P1/P2 baselines) can score them unchanged:
    [{0: {"training": fold 0 training data, "validation": [(text, label), ...]}}]
"training" is fold 0's training data, used for calibration priors and few-shot examples.

Sets written to part3/data/robustness/:
    paraphrase-original.pkl   the 300 fold 0 validation tweets that were paraphrased, in paraphrases.json order
    paraphrase-dipper.pkl     their DIPPER paraphrases, in the same order (row i of one matches row i of the other)

Run from the repo root (after prepare_data.py and paraphrase.sh):
    python -m part3.make_robustness_sets
"""
import json
import os
import pickle

CV = "part3/data/cross_validation_sets.pkl"
PARAPHRASES = "part3/data/paraphrases/DipperParaphraser/0/paraphrases.json"
OUT = "part3/data/robustness"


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
