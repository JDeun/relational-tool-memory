"""Trust from paired holdouts, plus same-setting and direct controls."""

from math import fsum

import numpy as np
from rtm_repair_memodaydory_grid_bayes import posterior


def _trust(records, setting=None):
    contexts = sorted({x for x, _, _ in records})
    if len(contexts) < 2:
        return 0.0
    errors = []
    for held in contexts:
        train = [row for row in records if row[0] != held]
        scores = posterior(train, held, setting=setting)["scores"]
        for x, option, success in records:
            if x == held and (setting is None or option == setting):
                signed = 1.0 if success else -1.0
                errors.append((scores[option] - signed) ** 2)
    return max(0.0, 1.0 - fsum(errors) / (2 * len(errors)))


def _features(codes):
    # A free intercept, four signed bits, then all six distinct bit products.
    bits = 2 * ((np.asarray(codes)[:, None] >> np.arange(4)) & 1) - 1
    i, j = np.triu_indices(4, 1)
    return np.column_stack((np.ones(len(codes)), bits, bits[:, i] * bits[:, j]))


def _controls(records, context):
    codes = np.array([2 * x + option for x, option, _ in records])
    y = np.array([1.0 if outcome else -1.0 for _, _, outcome in records])
    near = np.empty(2)
    for option in range(2):
        same = codes % 2 == option
        distances = np.array([int((k // 2) ^ context).bit_count() for k in codes[same]])
        near[option] = y[same][distances == distances.min()].mean()

    x = _features(codes)
    gram = x.T @ x + np.eye(x.shape[1])
    gram[0, 0] -= 1
    weight = np.linalg.solve(gram, x.T @ y)
    test = _features([2 * context, 2 * context + 1])
    # The normal equations have integer coefficients. Recover their rational
    # grid to avoid a tiny positive roundoff changing a true tie into success.
    denominator = round(np.linalg.det(gram))
    numerator = np.rint(weight * denominator)
    if not np.array_equal(gram @ numerator, denominator * (x.T @ y)):
        raise ArithmeticError("Ridge numerator did not satisfy the normal equations")
    return near, (test @ numerator) / denominator


def signals(records, context):
    """Compute each output in actual setting order without mutating history."""
    joint = posterior(records, context)
    contexts = {x for x, _, _ in records}
    if len(records) != 12 or len(contexts) != 6 or context in contexts:
        raise ValueError("Expected six paired inputs and an unseen query")
    rows = [(int(x), int(option), bool(success)) for x, option, success in records]
    context = int(context)
    tau = np.full(2, _trust(rows))
    raw = joint["scores"]
    single_score = np.array(
        [posterior(rows, context, setting=i)["scores"][i] for i in range(2)]
    )
    single_tau = np.array([_trust(rows, setting=i) for i in range(2)])

    edited = rows.copy()
    i = next(
        i for i, (x, option, _) in enumerate(rows) if x == rows[0][0] and option == 0
    )
    x, option, success = rows[i]
    edited[i] = (x, option, not success)
    bad = _trust(edited) * posterior(edited, context)["scores"]
    edited[i] = rows[i]
    restored = _trust(edited) * posterior(edited, context)["scores"]
    near, ridge = _controls(rows, context)
    return {
        "q": tau * raw,
        "score": raw,
        "tau": tau,
        "single": single_tau * single_score,
        "singleScore": single_score,
        "bad": bad,
        "restored": restored,
        "mass": joint["mass"],
        "variance": joint["variance"],
        "joint": joint["joint"],
        "near": near,
        "ridge": ridge,
    }
