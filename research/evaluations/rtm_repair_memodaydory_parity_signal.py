"""Predict a change across settings from paired observations at five inputs."""

import numpy as np
from rtm_repair_memodaydory_grid_bayes import _index, posterior


def _effects(records, x):
    if not isinstance(records, (tuple, list)) or len(records) != 10:
        raise ValueError("Expected ten observations")
    pairs = {}
    for row in records:
        if not isinstance(row, (tuple, list)) or len(row) != 3:
            raise ValueError("Expected (context, setting, outcome)")
        c, s, y = row
        c, s = _index(c, 8), _index(s, 2)
        pair = pairs.setdefault(c, {})
        if c == x or s in pair or not isinstance(y, (bool, np.bool_)):
            raise ValueError(
                "Expected a unique setting and Boolean outcome outside the query"
            )
        pair[s] = bool(y)
    if len(pairs) != 5:
        raise ValueError("Expected both settings at each of five inputs")
    return {c: pair[0] != pair[1] for c, pair in pairs.items()}


def _affine(effects, x):
    # Each model uses one shared error rate k/8. Sum integer likelihoods in
    # units of 8^-n, and likelihood times the new change probability in 8^(-n-1).
    weight = positive = matches = exact_positive = 0
    n = len(effects)
    for mask in range(8):
        for bias in (0, 1):
            prediction = ((mask & x).bit_count() + bias) % 2
            errors = sum(
                ((mask & c).bit_count() + bias) % 2 != y for c, y in effects.items()
            )
            if errors == 0:
                matches += 1
                exact_positive += prediction
            for k in range(5):
                likelihood = k**errors * (8 - k) ** (n - errors)
                weight += likelihood
                positive += likelihood * (8 - k if prediction else k)
    # Equal family priors. A fair coin assigns (4/8)^n to the evidence.
    fair = 16 * 5 * 4**n
    return {
        "affine": positive / (8 * weight),
        "exact": exact_positive / matches if matches else 0.5,
        "support": weight / (weight + fair),
        "mixture": (positive + 4 * fair) / (8 * (weight + fair)),
        "fit": matches > 0,
    }


def infer(records, x):
    """Return predictive probabilities of a change and the exact-fit indicator."""
    x = _index(x, 8)
    effects = _effects(records, x)
    distance = min((c ^ x).bit_count() for c in effects)
    nearest = [y for c, y in effects.items() if (c ^ x).bit_count() == distance]
    data = [(c, 0, y) for c, y in effects.items()]
    subset = posterior(data, x, setting=0)
    return {
        **_affine(effects, x),
        "iid": 0.5,
        "frequency": (1 + sum(effects.values())) / (2 + len(effects)),
        "nearest": sum(nearest) / len(nearest),
        "subset": (1.0 + float(subset["scores"][0])) / 2,
    }
