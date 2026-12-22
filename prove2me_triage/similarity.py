"""Small dependency-free TF-IDF used to shortlist duplicate candidates before the LLM call."""
import math
import re
from collections import Counter

_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{1,}|\d{3,}")
_STOP = set(
    "the a an and or of to in on for is are be with this that it as by at from not no can could would should "
    "we i you they our your their was were has have had if when which what but so do does did into than then "
    "there these those its also only all any more most other such same each very just about using use used".split()
)


def tokenize(text: str) -> list[str]:
    toks = []
    for t in _TOKEN.findall(text.lower()):
        if t in _STOP:
            continue
        toks.append(t)
        if "." in t:  # split qualified Lean names but keep the full one too
            toks.extend(p for p in t.split(".") if len(p) > 2 and p not in _STOP)
    return toks


def rank(query: str, docs: dict[str, str], k: int) -> list[tuple[str, float]]:
    if not docs:
        return []
    tokenized = {key: Counter(tokenize(text)) for key, text in docs.items()}
    q = Counter(tokenize(query))
    n = len(tokenized) + 1
    df: Counter = Counter()
    for counts in list(tokenized.values()) + [q]:
        df.update(counts.keys())
    idf = {t: math.log(n / c) + 1.0 for t, c in df.items()}

    def vec(counts: Counter) -> dict[str, float]:
        v = {t: (1 + math.log(c)) * idf[t] for t, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    qv = vec(q)
    scores = []
    for key, counts in tokenized.items():
        dv = vec(counts)
        scores.append((key, sum(w * dv.get(t, 0.0) for t, w in qv.items())))
    scores.sort(key=lambda s: s[1], reverse=True)
    return scores[:k]
