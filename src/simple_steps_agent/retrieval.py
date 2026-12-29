"""
retrieval.py — the few documents (tool cards, example goals) closest to a query.

With ``embed`` (texts -> vectors) by cosine similarity; without it, or when it
fails, by the words they share, which is enough for a small, curated catalog.
"""

from __future__ import annotations

import math
import re
from typing import Callable, List, Mapping, Optional, Sequence, Set

Embed = Callable[[List[str]], Sequence[Sequence[float]]]

_WORD = re.compile(r"[a-z0-9]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_COMMON = frozenset("a an and are as at by each for from in into is it its of on one or per "
                    "that the their then this to with".split())


def words(text: str) -> Set[str]:
    """The words of *text*. Names are split, so ``line_total`` matches "line
    total", and a plural matches its singular."""
    found = _WORD.findall(_CAMEL.sub(" ", text).lower())
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in found if w not in _COMMON}


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    size = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / size if size else 0.0


def _overlap(query: Set[str], doc: Set[str]) -> float:
    return len(query & doc) / math.sqrt(len(doc) or 1)


def rank(query: str, docs: Mapping[str, str], k: int, embed: Optional[Embed] = None) -> List[str]:
    """The keys of the *k* documents closest to *query*, best first; ties keep
    the order of *docs*. All of them when there are no more than *k*."""
    names = list(docs)
    if len(names) <= k:
        return names
    scores: Optional[List[float]] = None
    if embed is not None:
        try:
            vectors = embed([query, *docs.values()])
            if len(vectors) == len(names) + 1:
                scores = [_cosine(vectors[0], v) for v in vectors[1:]]
        except Exception:  # noqa: BLE001 — no embeddings here: rank by words instead
            scores = None
    if scores is None:
        wanted = words(query)
        scores = [_overlap(wanted, words(text)) for text in docs.values()]
    order = sorted(range(len(names)), key=lambda i: -scores[i])
    return [names[i] for i in order[:k]]
