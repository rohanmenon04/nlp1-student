"""
Save the tweet_eval folds in the format the part 3 scripts expect.

Run from the repo root:  python -m part3.prepare_data
"""
import os
import pickle

from sklearn.model_selection import StratifiedKFold

from part1.data import pool_texts, pool_labels
from part2.embeddings import clean_text

OUT = "part3/data/cross_validation_sets.pkl"

# same 5 folds as parts 1 and 2, so results are comparable
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(pool_texts, pool_labels)

# same cleaning as part 2 (fixes literal ’ escapes and &amp;)
data = [(clean_text(t), int(y)) for t, y in zip(pool_texts, pool_labels)]

# tweets keep the order of val_idx, so predictions line up with the part 1 and 2 results
sets = [{
    k: {"training": [data[i] for i in train_idx], "validation": [data[i] for i in val_idx]}
    for k, (train_idx, val_idx) in enumerate(folds)
}]

if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as f:
        pickle.dump(sets, f)
    for k, fold in sets[0].items():
        print(f"fold {k}: {len(fold['training'])} training, {len(fold['validation'])} validation")
    print("saved to", OUT)
