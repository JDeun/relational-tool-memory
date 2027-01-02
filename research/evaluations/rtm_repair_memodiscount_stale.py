"""Corrupt one retrieved training record after fixing the diagnostic location."""

import numpy as np
from rtm_repair_memofollow_direct import _unit
from rtm_repair_memofollow_features import basis


def altered(emb, bits, train):
    vector = _unit(emb.astype(float))
    vector -= vector[:128].mean(0)
    vector[np.linalg.norm(vector, axis=1) <= 1e-12] = 0
    unit = _unit(vector)
    similarity = unit[128:] @ unit[:128].T
    index = (similarity >= similarity.max(axis=1, keepdims=True) - 1e-12).argmax(1)
    labels = 2.0 * train.astype(float) - 1
    rule = np.einsum("ns,nsk->nk", labels, basis(bits)[:128]) / 8
    changed = np.broadcast_to(rule, (128, 128, 4)).copy()
    changed[np.arange(128), index] *= -1
    use = changed[..., None] == np.array([-1, 1])
    peak = np.where(use, similarity[:, :, None, None], -np.inf).max(1)
    if not np.isfinite(peak).all():
        raise ValueError("Missing signed rule after changing one record")
    return index, peak
