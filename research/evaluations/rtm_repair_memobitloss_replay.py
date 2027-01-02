"""Independent replay of full-rule and statewise Bayes response decoders."""

import numpy as np

_TOL = 1e-12


def _rules():
    # Canonical states use quantity as the high bit, partner change as the low bit.
    table = []
    for state in range(8):
        q, m, p = state >> 2, (state >> 1) & 1, state & 1
        table.append([q, 1 - q, m, 1 - m, p, 1 - p, m == p, m != p])
    return np.asarray(table, dtype=bool).T


def _state_order(bits):
    if (
        bits.shape != (256, 8, 5)
        or bits.dtype.kind not in "biu"
        or not np.isin(bits, (0, 1)).all()
    ):
        raise ValueError("Invalid approval records")
    a, b, c, d, q = bits.astype(np.int64).transpose(2, 0, 1)
    index = (q << 2) | ((a ^ b) << 1) | (c ^ d)
    if not np.all(np.sort(index, axis=1) == np.arange(8)):
        raise ValueError("Expected each state once per sentence")
    return index


def _normalize(x):
    length = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, length, out=np.zeros_like(x), where=length > _TOL)


def _best(emb, rules, state, train):
    if (
        emb.ndim != 2
        or emb.shape[0] != 256
        or not emb.shape[1]
        or emb.dtype.kind != "f"
        or not np.isfinite(emb).all()
    ):
        raise ValueError("Invalid embeddings")
    if train.shape != (128, 8) or not np.isin(train, (0, 1)).all():
        raise ValueError("Invalid training answers")
    unit = _normalize(emb.astype(np.float64))
    centered = _normalize(unit - unit[:128].mean(axis=0))
    cosine = centered[128:] @ centered[:128].T
    best = np.full((128, 8), -np.inf)
    for i, profile in enumerate(train):
        matches = np.flatnonzero((rules[:, state[i]] == profile).all(axis=1))
        if matches.size != 1:
            raise ValueError("Unknown training rule")
        k = matches.item()
        best[:, k] = np.maximum(best[:, k], cosine[:, i])
    if not np.isfinite(best).all():
        raise ValueError("Missing training rule")
    return best


def replay(emb, bits, train, choice, beta, order, prob):
    """Return both report branches in each evaluation sentence's displayed order."""
    for values, length, limit in ((choice, 128, 8), (order, 8192, 128)):
        if (
            values.shape != (length,)
            or values.dtype.kind not in "iu"
            or not ((values >= 0) & (values < limit)).all()
        ):
            raise ValueError("Invalid query or sentence index")
    if (
        prob.shape != (8192,)
        or prob.dtype.kind != "f"
        or not ((0 < prob) & (prob < 1)).all()
    ):
        raise ValueError("Expected probabilities strictly between zero and one")
    if np.ndim(beta) != 0 or not np.isfinite(beta) or beta < 0:
        raise ValueError("Invalid inverse temperature")

    rules = _rules()
    states = _state_order(bits)
    prior = float(beta) * _best(emb, rules, states, train)
    support = rules[:, choice[order]].T
    displayed = states[128:][order]
    log_match = np.log(prob.astype(np.float64))
    log_other = np.log1p(-prob.astype(np.float64))
    out = np.empty((8192, 2, 8, 2), dtype=bool)
    for report in (0, 1):
        score = prior[order] + np.where(
            support == report, log_match[:, None], log_other[:, None]
        )
        score -= score.max(axis=1, keepdims=True)
        first = (score >= -_TOL).argmax(axis=1)
        out[:, report, :, 0] = rules[first[:, None], displayed]

        # Sum probability mass over the four compatible hypotheses per state,
        # then permute the canonical decisions back to the displayed order.
        weights = np.exp(score)
        yes = (weights @ rules) / weights.sum(axis=1, keepdims=True)
        out[:, report, :, 1] = np.take_along_axis(yes, displayed, axis=1) > 0.5 + _TOL
    return out
