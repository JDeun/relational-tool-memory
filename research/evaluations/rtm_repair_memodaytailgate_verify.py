"""R9500. Verify relevance learning, conditional decisions and the oracle diagnostic."""

import numpy as np
import rtm_repair_memodaytailgate_fit as m
import rtm_repair_memodaytailpair_data as pair
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytwinnative_audit import decisions, eq, intervals


def differences(x):
    left, right = x.astype(np.float64)
    return np.maximum(left, right) - np.minimum(left, right)


def certify(training, labels, reader, test, margin):
    """Check the primal equations and project held-out pairs in raw coordinates."""
    width = training.shape[-1]
    eq(training.shape, (2, 64, 4, width))
    eq(test.shape, training.shape)
    target = np.where(labels[..., 0] == labels[..., 1], -1.0, 1.0)
    train = differences(training)
    check = differences(test)
    errors = []
    prediction = np.empty((64, 4))
    for lang in (0, 1):
        mu, scale, w, b = [
            reader["relevant_" + key][lang] for key in ("loc", "sd", "w", "bias")
        ]
        x = train[lang::2].reshape(128, width)
        y = target[lang::2].ravel()
        sd = x.std(0)
        sd[sd < 1e-9] = 1
        for actual, expected in ((mu, x.mean(0)), (scale, sd), (b, y.mean())):
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)
        z = (x - mu) / scale
        residual = z @ w + b - y
        gradient = z.T @ residual + 0.1 * width * w
        error = np.abs(np.append(gradient, residual.sum())).max()
        if not np.isfinite(error) or error > 1e-7:
            raise ValueError("Ridge objective failed")
        errors.append(error)
        prediction[lang::2] = (check[lang::2] - mu) @ (w / scale) + b
    predicted = prediction.reshape(16, 16)
    np.testing.assert_allclose(margin, predicted, rtol=0, atol=1e-9, equal_nan=False)
    eq(margin > 0, predicted > 0)
    return np.asarray(errors), np.max(np.abs(margin - predicted))


def reconstruct(reference, active):
    """Rebuild each arm one trust level at a time from the original scores."""
    baseline = reference[6, 4]
    result = np.empty_like(reference)
    result[2] = baseline
    result[6:9] = reference[[0, 6, 7]]
    for a, old in ((0, 0), (1, 1), (3, 3), (4, 6), (5, 7)):
        neutral = reference[2, 4] if old < 2 else reference[old, 4]
        for k in range(9):
            score = baseline.copy()
            if k != 4:
                changed = active & (reference[old, k] != neutral)
                score[changed] = reference[old, k][changed] - neutral[changed]
            result[a, k] = score
    result[9] = result[0]
    return result


def oracle(reference, facts, truth, tick):
    """Use the true conflict bit only to diagnose the gate on the stale phase."""
    conflict = facts[..., 0] != facts[..., 1]
    candidate = reconstruct(reference, conflict)[0] > 0
    total = np.zeros(tick.shape[:2], np.int64)
    for site in range(32):
        ctx = site % 16
        actual = facts[ctx].T[(truth[..., site] < 0).astype(int)]
        answer = candidate[tick[..., 1, site], ctx]
        total += (answer == actual).sum(axis=(-3, -2, -1))
    return total / (truth.shape[0] * truth.shape[1])


def checks(s):
    relevant = s["accuracy"] >= 0.6
    passed = (s["gain"][:, 0, 0] >= 8) & (s["ci"][:, 0, 0, :, 0] > 0)
    robust = s["gain"][:, 0, 1, 1:].min(1) >= -1
    eq(s["improved"], relevant & s["restored"] & passed[:, 6])
    eq(s["superior"], relevant & s["restored"] & passed[:, 1:].all(1) & robust)


def report():
    training = _labels(pair.focus.read(9267)["train_index"], 926701)
    index = pair.read(9482)["index"]
    facts = _labels(index, 948201).reshape(16, 16, 2)
    conflict = facts[..., 0] != facts[..., 1]
    bank = pair.read(9483)
    reference = pair.read(9489)["scores"]
    previous = pair.read(9491)
    fitted, policy, s = map(m.read, (9497, 9498, 9499))
    eq(policy["scores"].shape, (2, 10, 9, 16, 16))
    eq(policy["margin"].shape, (2, 16, 16))
    gradient, errors, expected = [], [], []
    for i, width in enumerate((1024, 1536)):
        raw = pair.read(9484 + i)["x"]
        eq(raw.shape[-1], width)
        margin = policy["margin"][i]
        grad, error = certify(
            raw, training, heads(fitted, i), pair.read(9487 + i)["x"], margin
        )
        gradient.append(grad)
        errors.append(error)
        eq(policy["scores"][i], reconstruct(reference[i], margin > 0))
        table = np.array(
            [
                [(margin[conflict == k] <= 0).sum(), (margin[conflict == k] > 0).sum()]
                for k in (False, True)
            ]
        )
        eq(s["confusion"][i], table)
        eq(s["accuracy"][i], (conflict == (margin > 0)).mean())
        expected.append(oracle(reference[i], facts, bank["truth"], s["tick"]))
    eq(s["oracle"], np.asarray(expected))
    decisions(index, bank, bank, policy["scores"], s)
    intervals(s)
    checks(s)
    valid = previous["hooks"] & previous["reproduced"]
    return {
        "run": 9500,
        "registration": m.REG,
        "sources": [
            m.PINS[k]
            for k in (
                9267,
                9482,
                9483,
                9484,
                9485,
                9487,
                9488,
                9489,
                9491,
                9497,
                9498,
                9499,
            )
        ],
        "layout": "Ridge normal equations by model and language, maximum margin error, relevance accuracy, independent true-conflict diagnostic and gated conclusions requiring R9491 integrity.",
    }, {
        "reproduced": np.asarray(True),
        "gradient": np.asarray(gradient),
        "marginError": np.asarray(errors),
        "accuracy": s["accuracy"],
        "oracle": np.asarray(expected),
        "improved": valid & s["improved"],
        "superior": valid & s["superior"],
    }


if __name__ == "__main__":
    m.io.save(m.file(9500, "verify"), *report())
