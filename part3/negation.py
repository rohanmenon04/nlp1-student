"""
Q4(c): rule-based negation of tweets, for a CheckList-style directional test (Ribeiro et al., 2020).

negate(text) inserts a single negation at the first auxiliary verb or first-person opinion verb it finds:
    "I'm so excited"         -> "I'm not so excited"
    "this is the best day"   -> "this is not the best day"
    "you can come tomorrow"  -> "you cannot come tomorrow"
    "I love the Dead"        -> "I don't love the Dead"
It returns None when no rule applies, so only tweets with a clear place for the negation are used.
Only one clause is negated, so in long tweets the negation may miss the part carrying the sentiment:
that is what the hand check (negation_quality_check.csv) is for.
"""
import re

APOS = "['’]"  # straight and curly apostrophes
# tweets that already contain a negation are skipped, so we only ever add one
HAS_NEGATION = re.compile(rf"\b(not|no|never|nothing|nobody|none|cannot|dont|cant|wont|isnt|doesnt|didnt)\b|n{APOS}t\b", re.I)
# a question ("Is it...?", "Can you...?") would become ungrammatical, so skip auxiliaries followed by a pronoun
PRONOUN = r"(?!\s+(?:i|it|he|she|you|we|they|there|this|that|u)\b)"

RULES = [
    # contractions: I'm, it's, that's, he's, she's, there's, we're, they're, you're  ->  "... not"
    (re.compile(rf"\b(?:i{APOS}m|it{APOS}s|that{APOS}s|he{APOS}s|she{APOS}s|there{APOS}s|"
                rf"we{APOS}re|they{APOS}re|you{APOS}re)(?=\s)", re.I), lambda m: m.group(0) + " not"),
    # forms of "be"
    (re.compile(rf"\b(?:am|is|are|was|were){PRONOUN}(?=\s)", re.I), lambda m: m.group(0) + " not"),
    # modals (can -> cannot)
    (re.compile(rf"\bcan{PRONOUN}(?=\s)", re.I), lambda m: m.group(0) + "not"),
    (re.compile(rf"\b(?:will|would|should|could|must){PRONOUN}(?=\s)", re.I), lambda m: m.group(0) + " not"),
    # first-person opinion verbs: "I love" -> "I don't love"
    (re.compile(r"\b(?:i|we|you|they)\s+(?=(?:love|like|hate|want|need|enjoy|think|know|feel|miss|wish|hope|"
                r"believe|agree|care|recommend|trust|deserve)\b)", re.I), lambda m: m.group(0) + "don't "),
]


def negate(text):
    """Negate the first clause with a matching rule; None if the tweet already has a negation or no rule fits."""
    if HAS_NEGATION.search(text):
        return None
    matches = [(m.start(), m, fn) for regex, fn in RULES for m in [regex.search(text)] if m]
    if not matches:
        return None
    _, m, fn = min(matches, key=lambda x: x[0])  # the leftmost match
    return text[:m.start()] + fn(m) + text[m.end():]
