"""R6849. Independent SVD reconstruction and priority grading for paired writes."""

import numpy as np

READERS = ("internal", "tangent", "unpaired", "old", "off", "neutral")
TIE = 1e-12
TOL = 1e-10
BYPASS_TOL = 0.002


def _real(value, shape):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Missing or invalid real-valued input")
    return x.astype(float, copy=False)


def _pairs(indices, shape):
    if (
        indices.shape != shape
        or indices.dtype.kind not in "iu"
        or not np.array_equal(np.sort(indices.ravel()), np.arange(48))
    ):
        raise ValueError("Each of the 48 requests must occur exactly once")
    return indices.reshape(24, 2)


def _contrast(x):
    # The two role signs and two presentation signs act on separate axes.
    return np.einsum("nro...,r,o->n...", x, [0.5, -0.5], [0.5, -0.5])


def _fit(rows, labels):
    """Solve the unit-penalty primal problem using a thin SVD of training rows."""
    scale = np.linalg.norm(rows.ravel()) / np.sqrt(len(rows))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Zero or invalid training scale")
    left, singular, right = np.linalg.svd(rows / scale, full_matrices=False)
    coef = right.T @ ((left.T @ labels) * singular / (1 + singular**2))
    return scale, coef


def reconstruct(pairs, previous, run):
    """Only old requests and the registered pair orientation enter the two fits."""
    pairs = _pairs(pairs, (24, 2))
    if run["gradient"].ndim != 5 or not run["gradient"].size:
        raise ValueError("Missing two-depth gradient")
    shape = (2, run["gradient"].shape[-1])
    old = _real(previous["gradient"], (96, 2, 2, *shape))[48:]
    fresh = _real(run["gradient"], (48, 2, 2, *shape))
    train = _contrast(old).reshape(48, -1)
    query = _contrast(fresh).reshape(48, -1)
    differences = np.einsum("nkd,k->nd", train[pairs], [0.5, -0.5])
    scale, coef = _fit(differences, np.ones(24))
    center = train.mean(0)
    offset = (center @ coef) / scale
    errors = np.array(
        [
            abs(_real(run["scale"], ()) - scale),
            abs(_real(run["coef"], shape).ravel() - coef).max(),
            abs(_real(run["offset"], ()) - offset),
        ]
    )
    if errors.max() > TOL or np.linalg.norm(coef) == 0:
        raise ValueError("Paired coefficients, scale or offset disagree")
    labels = np.empty(48)
    labels[pairs[:, 0]] = 1
    labels[pairs[:, 1]] = -1
    other_scale, other = _fit(train - center, labels)
    old_scale = _real(previous["scale"], ())
    if old_scale <= 0:
        raise ValueError("Expected a positive prior gradient scale")
    old_coef = _real(previous["coef"], shape).ravel()
    signed = _real(run["signed"], (48, 2, 2, 2, 2))
    base = _real(run["base"], (48, 2, 2, 2))
    polarity = _contrast(signed[..., 0] - signed[..., 1])
    impulse = (polarity[:, 0] - polarity[:, 1]) * np.linalg.norm(coef) / (0.1 * scale)
    # Invert and center once, then transform each log-odds vector independently.
    logits = np.stack(
        (
            2 * (impulse - offset),
            2 * ((query @ coef) / scale - offset),
            2 * (((query - center) @ other) / other_scale),
            2 * ((query @ old_coef) / old_scale),
            _contrast(base[..., 0] - base[..., 1]),
            np.zeros(48),
        )
    )
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite reconstructed log odds")
    ordinary = np.asarray(run["ordinaryError"])
    if (
        ordinary.ndim != 1
        or not ordinary.size
        or ordinary.dtype.kind != "f"
        or not np.isfinite(ordinary).all()
        or (ordinary < 0).any()
        or ordinary.max() > BYPASS_TOL
    ):
        raise ValueError("Ordinary bypass differs from the original logits")
    return np.exp(-np.logaddexp(0.0, -logits)), errors, ordinary.max()


def verify(data, previous, runs, policy, score):
    """Rebuild both readers before consulting the independent test permutation."""
    if len(previous) != 2 or len(runs) != 2:
        raise ValueError("Both registered backbones are required")
    rows = [
        reconstruct(data["trainPairs"], old, new)
        for old, new in zip(previous, runs, strict=True)
    ]
    probability, fit, ordinary = (np.stack(v) for v in zip(*rows, strict=True))
    stored = _real(policy["probability"], (2, 6, 48))
    if stored.min() < 0 or stored.max() > 1:
        raise ValueError("Invalid priority probabilities")
    probability_error = abs(probability - stored).max(-1)
    if probability_error.max() > TOL:
        raise ValueError("Priority probabilities do not match reconstructed logits")

    # The last index of a pair gives the priority. Score both orientations at
    # the original request IDs, independently of the policy's predicted labels.
    pairs = _pairs(score["pairs"], (6, 2, 2, 2))
    hit = np.empty_like(probability)
    brier = np.empty_like(probability)
    for side, ids in enumerate(pairs.T):
        margin = (probability[..., ids] - 0.5) * (1 - 2 * side)
        hit[..., ids] = np.where(abs(margin) <= TIE, 0.5, margin > 0)
        brier[..., ids] = (0.5 - margin) ** 2
    recorded_hit = _real(score["hit"], hit.shape)
    recorded_brier = _real(score["brier"], brier.shape)
    np.testing.assert_array_equal(recorded_hit, hit)
    brier_error = abs(brier - recorded_brier).max(-1)
    if brier_error.max() > TOL:
        raise ValueError("Incorrect Brier scores")
    return {
        "fitError": fit,
        "ordinaryError": ordinary,
        "probabilityError": probability_error,
        "hitError": abs(hit - recorded_hit).max(-1),
        "brierError": brier_error,
        "maxOrdinaryError": ordinary.max(),
        "maxFitError": fit.max(),
        "maxProbabilityError": probability_error.max(),
        "maxHitError": abs(hit - recorded_hit).max(),
        "maxBrierError": brier_error.max(),
        "maxError": np.asarray(
            max(fit.max(), probability_error.max(), brier_error.max())
        ),
        "passed": np.asarray(True),
    }


def report():
    import rtm_repair_impulse_data as prev
    import rtm_repair_pairwrite_data as src

    if tuple(src.MODELS) != ("qwen", "gemma") or tuple(src.READERS) != READERS:
        raise ValueError("Unexpected reader or model order")
    io, pins = src.io, src.PINS
    data = io.load(src.DEST, pins[6844])
    previous = [
        io.load(prev.file(n, name), pins[n]) for n, name in enumerate(src.MODELS, 6836)
    ]
    runs = [
        io.load(src.file(n, name), pins[n]) for n, name in enumerate(src.MODELS, 6845)
    ]
    policy = io.load(src.file(6847, "policy"), pins[6847])
    score = io.load(src.file(6848, "score"), pins[6848])
    return {
        "run": 6849,
        "registration": src.REG,
        "sources": [pins[n] for n in (6836, 6837, 6844, 6845, 6846, 6847, 6848)],
        "freeze": pins[6847],
        "models": src.MODELS,
        "readers": READERS,
        "layout": (
            "Independent thin SVD of paired and unpaired old training examples. Model first. "
            "Fit errors retain scale, coefficient and offset. Probability, hit and Brier "
            "errors retain reader and maximize over new requests. MaxError excludes ordinary "
            "bypass drift, checked separately against the 0.002 limit."
        ),
    }, verify(data, previous, runs, policy, score)


if __name__ == "__main__":
    import rtm_repair_pairwrite_data as src

    src.io.save(src.file(6849, "verify"), *report())
