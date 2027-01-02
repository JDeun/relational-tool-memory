"""Map observed DP transcripts to an explanation bank and a report direction."""

import numpy as np
from rtm_repair_memodayresolve_policy import choose
from rtm_repair_memodaytwincache_exact import _likelihood


def classify(groups):
    if groups.shape[-1] != 32 or not np.isin(groups, range(6)).all():
        raise ValueError("Expected 32 evidence classes in 0..5")
    counts = np.stack([(groups == k).sum(-1) for k in range(1, 6)], -1)
    if (counts[..., :2].sum(-1) + 2 * counts[..., 2:].sum(-1) > 8).any():
        raise ValueError("Too many reads")
    unique, idx = np.unique(counts.reshape(-1, 5), axis=0, return_inverse=True)
    result = []
    for row in unique:
        a, b = _likelihood(tuple(row.tolist()), False)
        result.append(0 if a > b else 1 if b > a else 2)
    selected = np.asarray(result, np.uint8)[idx.reshape(groups.shape[:-1])]
    return np.broadcast_to(selected[..., None], groups.shape)


def routes(data):
    src = choose(data["old"], *(data[k][..., 4, :] for k in ("site", "reply", "prob")))
    ticks, prior = src["ticks"][[0, 2]] // 4
    return {"ticks": ticks, "cause": classify(src["groups"]), "prior": prior}
