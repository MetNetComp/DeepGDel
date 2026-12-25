"""Character vocabularies and padded token encoding."""

from collections import Counter

import torch


def vocabulary(strings):
    counts = Counter(c for s in strings for c in s)
    return {
        "tokens": "".join(sorted(counts)),
        "length": max(map(len, strings)),
    }


def encode(strings, spec):
    index = {c: i + 1 for i, c in enumerate(spec["tokens"])}
    length = max(map(len, strings))
    result = []
    for s in strings:
        unknown = set(s) - index.keys()
        if unknown:
            raise ValueError(f"Characters absent from checkpoint: {sorted(unknown)}")
        result.append([index[c] for c in s] + [0] * (length - len(s)))
    return torch.tensor(result, dtype=torch.long)
