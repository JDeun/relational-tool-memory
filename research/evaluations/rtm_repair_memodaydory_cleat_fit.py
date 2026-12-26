"""CLEAT readouts. Only primary training calls supply labels.

Linear fits group identical context/bank indices, retaining every training
example's weight. The paired objective weights each bank by one half and
uses one common ridge penalty. Kernel arms keep training examples in order.
"""

import numpy as np
from rtm_repair_memodaydory_cleat_grade import ARMS
from rtm_repair_memodaydory_luff_fit import _bits, _labels, _proof, _unit

_RIDGE = 0.1


def _linear(table, indices, labels, weight=1.0):
    """Return a primal vector via a frequency-weighted dual solve."""
    ids, group, count = np.unique(indices, return_inverse=True, return_counts=True)
    basis = table[ids]
    scale = np.sqrt(count * weight)
    features = basis * scale[:, None]
    targets = np.bincount(group, weights=labels) / count * scale
    gram = features @ features.T
    gram.flat[:: len(gram) + 1] += _RIDGE
    return features.T @ np.linalg.solve(gram, targets)


def _project(features, coef):
    # Match summation order for full tables and small independent replays.
    return np.einsum("...j,j->...", features, coef)


def _fit(cache, training, n=1024, replay_rows=8):
    if not 1 <= replay_rows <= n:
        raise ValueError("Unexpected replay count")

    def array(key, shape):
        x = np.asarray(cache[key])
        if x.shape != shape or x.dtype.kind not in "biuf":
            raise ValueError("Bad shape or type for " + key)
        return x

    zero_shape = np.shape(cache["zero"])
    if len(zero_shape) != 2 or min(zero_shape) <= 0:
        raise ValueError("Expected a feature table")
    contexts, width = zero_shape
    if n == 1024 and (contexts, width, replay_rows) != (512, 6144, 8):
        raise ValueError("Unexpected CLEAT cache dimensions")

    def index(key):
        values = array(key, (2 * n,))
        if (
            values.dtype.kind not in "iu"
            or values.min() < 0
            or values.max() >= contexts
        ):
            raise ValueError("Unexpected context indices for " + key)
        return values.astype(np.int64, copy=False)

    chosen, other, front, back = map(index, ("chosen", "other", "front", "back"))
    role = array("role", (2 * n,))
    m = array("m", (2 * n,)).astype(np.float64)
    weak = array("weak", (2 * n,))
    if not np.isin(role, (0, 1)).all() or not np.isin(weak, (0, 1)).all():
        raise ValueError("Invalid role or weakness")
    if not np.isin(m, (-1, 1)).all():
        raise ValueError("Invalid polarity")
    y = _labels(training["calls"], n)
    canonical = m[:n] * y
    bank = (m < 0).astype(np.int64)
    active = bank * contexts + chosen
    opposite = (1 - bank) * contexts + chosen
    paired_indices = np.concatenate((active[:n], opposite[:n]))
    paired_labels = np.concatenate((y, -y))
    scores = np.empty((len(ARMS), n), dtype=np.float64)
    flipped = np.empty_like(scores)
    raw = {"trainLabels": y, "scores": scores, "flipScores": flipped}
    done = set()

    def store(name, score, flip, coef):
        i = ARMS.index(name)
        scores[i], flipped[i] = score, flip
        raw["coef_" + name] = coef
        done.add(name)

    def signed(name, z, coef):
        score = z * m[n:]
        store(name, score, -score, coef)

    # Bank zero represents positive polarity, independent of a row's history.
    for name in ("internal", "branch", "output"):
        banks = array(name, (2, contexts, width))
        table = _unit(banks.reshape(2 * contexts, width))[0]
        coef = _linear(table, paired_indices, paired_labels, 0.5)
        z = _project(table, coef)
        main, alt = z[active[n:]], z[opposite[n:]]
        store(name, main, alt, coef)
        if name == "internal":
            store("reversed", alt, main, coef)
            store(
                "inverted",
                z[bank[n:] * contexts + other[n:]],
                z[(1 - bank[n:]) * contexts + other[n:]],
                coef,
            )
            diff = (main - alt) * 0.5
            store("diff", diff, -diff, coef)
            single = _linear(table, active[:n], y)
            one = _project(table, single)
            store("single", one[active[n:]], one[opposite[n:]], single)
            unsigned = _linear(table, chosen[:n], y)
            same = _project(table, unsigned)[chosen[n:]]
            store("unsigned", same, same, unsigned)

            replay = array("restore", (4, replay_rows, width))
            normalized, norms = _unit(replay)
            restored = _project(normalized, coef)
            raw.update(restoreNorm=norms, restoreScores=restored)
            original = banks.reshape(2 * contexts, width)
            sl = slice(n, n + replay_rows)
            proof = _proof(
                replay,
                restored,
                (original[active[sl]], original[opposite[sl]]),
                (main[:replay_rows], alt[:replay_rows]),
            )
            del original
        del table, banks

    # Form only the columns required by training contexts. Alternatives
    # below use the fitted direct4 vector without updating it.
    ids, inverse = np.unique(chosen[:n], return_inverse=True)
    joint = np.zeros((contexts, len(ids)), dtype=np.float64)
    for name in ("direct2", "direct4", "lexical", "channel"):
        key = "zero" if name == "direct4" else name
        dim = width
        if name in ("lexical", "channel"):
            shape = np.shape(cache[key])
            if len(shape) != 2 or shape[1] <= 0:
                raise ValueError("Expected feature columns for " + name)
            dim = 1024 if name == "lexical" and n == 1024 else shape[1]
        table = _unit(array(key, (contexts, dim)))[0]
        joint += table @ table[ids].T
        coef = _linear(table, chosen[:n], canonical)
        z = _project(table, coef)
        signed(name, z[chosen[n:]], coef)
        if name == "direct4":
            signed("front", z[front[n:]], coef)
            signed("back", z[back[n:]], coef)
            first_slot = np.where(role[n:] == 0, chosen[n:], other[n:])
            signed("marginal", z[first_slot], coef)
            unsigned = _linear(table, chosen[:n], y)
            same = _project(table, unsigned)[chosen[n:]]
            store("zero", same, same, unsigned)
        del table
    joint /= 4
    joint = (joint + joint * joint) * 0.5
    h = joint[chosen[:, None], inverse[None, :]]
    ridge = _RIDGE * np.eye(n)
    alpha = np.linalg.solve(h[:n] + ridge, canonical)
    signed("interaction", h[n:] @ alpha, alpha)
    prod = m[:, None] * m[None, :n]
    q = h * ((1 + prod) * 0.5)
    alpha = np.linalg.solve(q[:n] + ridge, y)
    store("quadratic", q[n:] @ alpha, (h[n:] * ((1 - prod[n:]) * 0.5)) @ alpha, alpha)

    if done != set(ARMS) or not all(np.isfinite(x).all() for x in raw.values()):
        raise ArithmeticError("Incomplete or nonfinite readout")
    uncertain = weak[n:].astype(bool)
    common = {
        "prior": _bits(m[n:] > 0),
        "role": _bits(role[n:]),
        "weak": _bits(uncertain),
    }
    predictions = {}
    for name, score, flip in zip(ARMS, scores, flipped, strict=True):
        bits, alt = score > 0, flip > 0
        predictions[name] = {
            **common,
            "bits": _bits(bits),
            "flip": _bits(alt),
            "ask": _bits(uncertain & (bits != alt)),
        }
    return predictions, raw, proof


def fit(cache, training):
    """Return prediction bits, private FP64 coefficients and replay evidence."""
    return _fit(cache, training)
