# The prompt and answer format, shared by generate.py and fine_tuning.py so they always match.
import re

# tweet_eval labels: 0 = negative, 1 = neutral, 2 = positive
LABELS = ["negative", "neutral", "positive"]
LETTERS = "ABC"

INSTRUCTION = (
    "You are a bot that predicts the sentiment of a tweet. "
    "The options are: (A) Negative, (B) Neutral, (C) Positive. "
    "Just respond with the letter of the sentiment (A/B/C)."
)


def format_input(text: str) -> str:
    return f"Input: {text}\nAnswer:"


def parse_answer(reply: str) -> int:
    """Turn the model's reply into a label id, or -1 if it isn't a clear answer."""
    reply = re.sub(r"^\W*(?:answer\b)?\W*", "", reply, flags=re.I)
    # a letter on its own, like "B", "B." or "B) Neutral", but not the word "A" in "A happy tweet"
    m = re.match(r"([ABC])(?=\s*$|\s*[).:,\n])", reply)
    if m:
        return LETTERS.index(m.group(1))
    # some replies use the label name instead of the letter
    for i, label in enumerate(LABELS):
        if reply.lower().startswith(label):
            return i
    return -1
