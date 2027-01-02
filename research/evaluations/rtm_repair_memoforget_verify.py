"""R7682. Independently propagate evidence across five history schedules."""

from functools import cache

import numpy as np
from rtm_repair_apimemo_verify import _check

# Probability that a single tool has no disagreement or a disagreement.
_AGREE = 0.61
_DIFF = 0.39
_CLEAN = 0.57


def schedule():
    t = np.arange(128)
    return np.stack(
        (
            np.full(128, 0.9),
            np.where(t < 64, 0.9, 0.1),
            np.where((64 <= t) & (t < 96), 0.1, 0.9),
            np.where((t // 16) % 2, 0.1, 0.9),
            np.full(128, 0.5),
        )
    )


def _same(q):
    # Joint probability of two disagreements and the same correct
    # source. Either both preferred sources or both weaker sources
    # are correct when the preferences agree.
    return q * (0.31**2 + 0.08**2) + (1 - q) * 2 * 0.31 * 0.08


def _step(q):
    # Only ordered pairs (C0,C2) and (C2,C0) generate a new sign.
    gain = 2 * _AGREE**2 * _same(q)
    loss = 2 * _AGREE**2 * (_DIFF**2 - _same(q))
    return np.array([loss, 1 - loss - gain, gain])


@cache
def _distribution(high, low, neutral):
    # The coefficient of x^j is the probability of total j - n.
    # For sums only the counts of the three event laws matter.
    if high:
        return np.convolve(_distribution(high - 1, low, neutral), _step(0.9))
    if low:
        return np.convolve(_distribution(high, low - 1, neutral), _step(0.1))
    if neutral:
        return np.convolve(_distribution(high, low, neutral - 1), _step(0.5))
    return np.ones(1)


def _positive(counts):
    probability = _distribution(*counts)
    zero = len(probability) // 2
    return probability[zero + 1 :].sum() + probability[zero] / 2


def _transition(q):
    # Column-stochastic clipped walk. At either end the extra mass
    # stays on the corresponding boundary instead of reflecting.
    neg, zero, pos = _step(q)
    matrix = (
        np.diag(np.full(5, zero))
        + np.diag(np.full(4, neg), 1)
        + np.diag(np.full(4, pos), -1)
    )
    matrix[0, 0] += neg
    matrix[-1, -1] += pos
    return matrix


def _rates(sequence):
    counts = np.column_stack([sequence == q for q in (0.9, 0.1, 0.5)]).astype(int)
    prefix = np.vstack((np.zeros(3, int), counts.cumsum(axis=0)))
    transitions = {q: _transition(q) for q in (0.9, 0.1, 0.5)}
    latest = np.array([_step(q)[2] for q in sequence])
    # The missing-feedback probability is independent of the regime.
    silence = _step(0.5)[1] ** np.arange(len(sequence) + 1)
    state = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    result = np.empty((len(sequence), 6))
    for t, q in enumerate(sequence):
        # All views of the history end just before the current pair.
        result[t] = (
            state[3:].sum() + state[2] / 2,
            _positive(prefix[t]),
            _positive(prefix[t] - prefix[max(t - 16, 0)]),
            latest[:t][::-1] @ silence[:t] + silence[t] / 2,
            0.5,
            (1 + np.sign(q - 0.5)) / 2,
        )
        state = transitions[q] @ state
    np.testing.assert_allclose(state.sum(), 1, atol=1e-12, rtol=0)
    return result


def _clean(vote):
    if (
        vote.shape != (2, 64, 8, 4, 20)
        or vote.dtype.kind != "i"
        or vote.min() < -1
        or vote.max() > 1
    ):
        raise ValueError("Invalid signed parity choices")
    sign = np.array([1, -1, -1, 1])
    target = np.outer(np.tile(sign, 2), sign)
    return (1 + vote * target[None, None, :, :, None]).mean(axis=(1, 2, 3)) / 2


def recount(x):
    q = schedule()
    follow = np.stack([_rates(seq) for seq in q])
    # Sum the three disjoint cases for one event in the pair. With
    # zero disagreements it can yield its check, and with two it can
    # receive a second check. A single disagreement is always checked.
    none = (1 - _DIFF**2) * _AGREE * _CLEAN + _DIFF**2 * _CLEAN**2
    one = 2 * _DIFF * _CLEAN
    same = _same(q)[..., None]
    two = _AGREE**2 * _DIFF**2 + (1 - _AGREE**2) * (
        follow * same + (1 - follow) * (_DIFF**2 - same)
    )
    restore = none + one + two
    parity = restore + _DIFF**2 * (_AGREE - _CLEAN) ** 2
    clean = _clean(np.asarray(x["vote"]))
    response = 0.5 + (2 * parity.mean(axis=1)[..., None, None] - 1) * (clean - 0.5)
    return {
        "restore": restore,
        "parity": parity,
        "followRate": follow,
        "response": response,
    }


def verify(x, z, y):
    _check({"q": z["q"]}, {"q": schedule()})
    result = recount(x)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memoforget_policy as p
    import rtm_repair_memosymmetry_data as src

    sources = (7674, 7680, 7681)
    paths = (src.file(7674, "policy"), p.file(7680, "policy"), p.file(7681, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7682,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Check every pre-update time point by a clipped Markov walk, regime-count generating polynomials, and a last-observation sum. Integrate the event classes for restoration and parity.",
    }
    if save:
        p.io.save(p.file(7682, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
