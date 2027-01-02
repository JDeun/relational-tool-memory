"""Direct priors for four observed frames. No online state beyond the supplied history.

Column 0..3 copies a snapshot, 4..6 mixes its four shared bit planes with
the latest snapshot, and 7 is fresh. No class labels or schedule are used.
"""

import numpy as np

KEYS = ("recent", "whole", "pooled", "adaptive", "logistic")
_WIDTH = 8
_BUCKETS = 32
_FEATURES = 126


def _checked(a, shape):
    a = np.asarray(a)
    if (
        a.ndim != 1 + len(shape)
        or a.shape[1:] != shape
        or not np.issubdtype(a.dtype, np.integer)
        or a.size == 0
        or np.any((a < 0) | (a > 15))
    ):
        raise ValueError("expected a nonempty batch of four-bit values")
    return a.astype(np.uint8, copy=False)


def _planes(h):
    # Each entry is one flag observed at all four endpoints of a given frame.
    return (h[..., None] >> np.arange(4, dtype=np.uint8)) & 1


def _mix(p, src, prev, dest):
    # A single shared mask must explain all four endpoints. A compatible bit
    # has one possible setting, or two if both source planes are identical.
    earlier = (p[:, src] == p[:, dest]).all(axis=1)
    latest = (p[:, prev] == p[:, dest]).all(axis=1)
    feasible = (earlier | latest).all(axis=1)
    prob = (0.5 * (earlier.astype(float) + latest)).prod(axis=1)
    return earlier.all(axis=1), latest.all(axis=1), feasible, prob


def _signature(p):
    # From the four-frame window classify the final two transitions.
    # Priority resolves coincident explanations deterministically:
    # held -> copied from an older frame -> shared mask -> unexplained.
    aa, ab, ac = (_mix(p, *idx) for idx in ((0, 1, 2), (1, 2, 3), (0, 2, 3)))
    first = np.select([aa[1], aa[0], aa[2]], [0, 1, 2], default=3)
    second = np.select([ab[1], ab[0] | ac[0], ab[2] | ac[2]], [0, 1, 2], default=3)
    initial_equal = (p[:, 0] == p[:, 1]).all(axis=(1, 2))
    ids = 16 * initial_equal + 4 * first + second
    return ids, first, second, initial_equal, (aa, ab, ac)


def _features(p):
    ids, first, second, initial_equal, tests = _signature(p)
    blocks = [
        np.ones((len(p), 1)),
        initial_equal[:, None],
        np.eye(4)[first],
        np.eye(4)[second],
        np.eye(_BUCKETS)[ids],
    ]
    for a in range(3):
        for b in range(a + 1, 4):
            equal = p[:, a] == p[:, b]
            blocks.extend(
                [
                    equal.all(axis=(1, 2))[:, None],
                    equal.mean(axis=1),
                    equal.all(axis=2),
                    equal.all(axis=1),
                ]
            )
    for _, _, valid, prob in tests:
        blocks.extend([valid[:, None], prob[:, None]])
    features = np.concatenate(blocks, axis=1)
    assert features.shape == (len(p), _FEATURES)
    return features


def _normalize(x):
    total = x.sum(axis=1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("no compatible component")
    return x / total


def _em(lik, groups, n, pseudo):
    """EM for P(Y|H) with a fixed positive pseudocount per enabled component."""
    prior = np.broadcast_to(pseudo / pseudo.sum(), (n, _WIDTH)).copy()
    for _ in range(40):
        resp = _normalize(lik * prior[groups])
        counts = np.stack(
            [np.bincount(groups, weights=r, minlength=n) for r in resp.T], axis=1
        )
        prior = _normalize(counts + pseudo)
    return prior


def _softmax(x):
    return _normalize(np.exp(x - x.max(axis=1, keepdims=True)))


def _regress(features, lik, pooled):
    """Marginal mixture log likelihood with L2 pull to the global solution."""
    base = np.log(pooled)
    w = np.zeros((_FEATURES, _WIDTH))
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    for i in range(1, 61):
        prior = _softmax(features @ w + base)
        resp = _normalize(prior * lik)
        # Exact derivative of sum_i log(sum_k prior_ik * likelihood_ik).
        g = features.T @ (resp - prior) - 16.0 * w
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g * g)
        w += 0.02 * (m / (1 - 0.9**i)) / (np.sqrt(v / (1 - 0.999**i)) + 1e-8)
    w[0] += base
    return w


def fit(h, y):
    from rtm_revive_stream import likelihood

    h = _checked(h, (4, 4))
    y = _checked(y, (4,))
    if len(h) != len(y):
        raise ValueError("batch lengths differ")
    lik = np.asarray(likelihood(h, y), dtype=np.float64)
    if (
        lik.shape != (len(h), _WIDTH)
        or not np.isfinite(lik).all()
        or (lik < 0).any()
        or (lik[:, -1] <= 0).any()
    ):
        raise ValueError("invalid component likelihoods")
    one = np.zeros(len(h), dtype=int)
    whole = _em(lik, one, 1, 0.25 * np.array([1, 1, 1, 1, 0, 0, 0, 1]))[0]
    pooled = _em(lik, one, 1, np.full(_WIDTH, 0.25))[0]
    p = _planes(h)
    adaptive = _em(lik, _signature(p)[0], _BUCKETS, 16.0 * pooled)
    logistic = _regress(_features(p), lik, pooled)
    return {
        "recent": np.eye(_WIDTH)[0].copy(),
        "whole": whole.copy(),
        "pooled": pooled.copy(),
        "adaptive": adaptive,
        "logistic": logistic,
    }


def cost(state):
    """Stored float64 scalars per stand-alone prior, including fixed entries."""
    return {name: int(state[name].size) for name in KEYS}


def infer(state, h):
    h = _checked(h, (4, 4))
    p = _planes(h)
    priors = {k: np.broadcast_to(state[k], (len(h), _WIDTH)).copy() for k in KEYS[:3]}
    priors["adaptive"] = state["adaptive"][_signature(p)[0]]
    priors["logistic"] = _softmax(_features(p) @ state["logistic"])
    return priors
