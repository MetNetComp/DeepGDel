"""Fixed, two-stage balancing of target-by-gene label matrices."""

import numpy as np
import torch


def eligible(y):
    ones = y.sum(axis=0)
    return 100 * np.maximum(ones, len(y) - ones) <= 95 * len(y)


def balanced(y, seed, training):
    rng = np.random.default_rng(seed)
    mask = np.ones_like(y, dtype=bool)

    def trim(v, keep):
        count = int(v.sum())
        excess = abs(2 * count - len(v))
        if excess:
            major = np.flatnonzero(v == (2 * count > len(v)))
            keep[rng.choice(major, excess, replace=False)] = False

    for v, keep in zip(y.T, mask.T):
        if v.min() != v.max():
            trim(v, keep)
    if not training:
        return mask

    # Preserve both states of mixed genes. Transfer global removals from
    # these already balanced columns to majority-class constant columns.
    first = mask.copy()
    kept = np.ones(mask.sum(), dtype=bool)
    trim(y[mask], kept)
    mask[mask] = kept
    mixed = np.ptp(y, axis=0) > 0
    major = np.bincount(y[first]).argmax()
    pool = np.flatnonzero(mask & ~mixed & (y == major))
    restore = first & ~mask & mixed
    mask[restore] = True
    replacement = np.random.default_rng(seed // 3 + 70001)
    mask.flat[replacement.choice(pool, restore.sum(), replace=False)] = False
    if not mask.any():
        raise ValueError("Training needs examples of both binary states")
    return mask


def orders(mask, panel, seed, epochs, batch_size):
    generator = torch.Generator().manual_seed(seed)
    pairs = np.argwhere(mask)
    nb = (len(pairs) + batch_size - 1) // batch_size
    for epoch in range(1, epochs + 1):
        raw = pairs[torch.randperm(len(pairs), generator=generator).numpy()]
        active = panel[raw[:, 1]]
        n = int(active.sum())
        rng = np.random.default_rng(seed + 100000 * epoch)
        if 0 < n <= nb:
            slots = np.floor((np.arange(n) + rng.random()) * nb / n).astype(int)
            offsets = rng.integers(batch_size, size=n)
            if slots[-1] == nb - 1 and len(raw) % batch_size:
                offsets[-1] = rng.integers(len(raw) % batch_size)
            ids = slots * batch_size + offsets
        elif n:
            ids = np.floor((np.arange(n) + rng.random()) * len(raw) / n).astype(int)
        else:
            yield torch.tensor(raw)
            continue
        free = np.ones(len(raw), bool)
        free[ids] = False
        out = np.empty_like(raw)
        out[ids], out[free] = raw[active], raw[~active]
        yield torch.tensor(out)
