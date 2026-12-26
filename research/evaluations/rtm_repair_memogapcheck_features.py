"""R8209. Fit a similarity scale on held-out training families and measure gaps."""

import numpy as np
from rtm_repair_memofollow_direct import _TOL, _canonical, _unit

_BETA = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 256], np.float64)


def _calibrate(sim, rules, group):
    # Exclude all eight examples in the query's wording family, including
    # its own opposite, before finding the best example of each rule.
    permitted = np.where(group[:, None] != group[None, :], sim, -np.inf)
    best = np.column_stack([permitted[:, rules == k].max(axis=1) for k in range(8)])
    shifted = best - best.max(axis=1, keepdims=True)
    logits = _BETA[:, None, None] * shifted[None]
    correct = logits[:, np.arange(128), rules]
    loss = (np.log(np.exp(logits).sum(axis=-1)) - correct).mean(axis=1)
    index = np.flatnonzero(loss - loss.min() <= _TOL)[0]
    return loss, np.asarray(_BETA[index])


def features(emb, bits, train, group, choice):
    """Use no held-out answers. Only the gap depends on the held-out conditions."""
    emb, bits, train, group, choice = map(np.asarray, (emb, bits, train, group, choice))
    if (
        emb.ndim != 2
        or emb.shape[0] != 256
        or not emb.shape[1]
        or emb.dtype.kind != "f"
        or not np.isfinite(emb).all()
    ):
        raise ValueError("Expected 256 finite context vectors")
    for name, labels, limit in (("group", group, 16), ("choice", choice, 8)):
        if (
            labels.shape != (128,)
            or labels.dtype.kind not in "iu"
            or (labels < 0).any()
            or (labels >= limit).any()
        ):
            raise ValueError(name)
    profile, _ = _canonical(bits, train)
    unique, rules = np.unique(profile, axis=0, return_inverse=True)
    rules = rules.reshape(-1)
    family_rule = 8 * group.astype(np.int64) + rules
    if len(unique) != 8 or not np.array_equal(np.sort(family_rule), np.arange(128)):
        raise ValueError("Every training family must contain each of eight rules once")

    raw = _unit(emb.astype(np.float64, copy=False))
    centered = raw - raw[:128].mean(axis=0)
    centered[np.linalg.norm(centered, axis=1) <= _TOL] = 0
    vectors = _unit(centered)
    sim = vectors @ vectors[:128].T
    loss, beta = _calibrate(sim[:128], rules, group)

    yes = profile[:, choice].T > 0
    if np.any(yes.all(axis=1) | ~yes.any(axis=1)):
        raise ValueError("Each queried state needs examples of both responses")
    zero = np.where(yes, -np.inf, sim[128:]).max(axis=1)
    one = np.where(yes, sim[128:], -np.inf).max(axis=1)
    return {"loss": loss, "beta": beta, "gap": np.abs(zero - one)}
