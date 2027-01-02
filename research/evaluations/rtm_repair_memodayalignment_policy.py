"""R8977. Reconstruct all potential decisions and audit served requests before grading."""

import numpy as np
import rtm_repair_memodayalignment_data as data


def combine(prob, pair):
    if (
        not np.isfinite(prob).all()
        or not np.isfinite(pair).all()
        or ((prob < 0) | (prob > 1)).any()
    ):
        raise ValueError("Invalid probabilities or readouts")
    choice = (prob > 0.5 + 1e-12).astype(np.int64)
    selected = pair.transpose(0, 2, 1, 3)[np.arange(64), choice]
    mid, late = selected[..., 0], selected[..., 1]
    early = (np.maximum(prob, 1 - prob)[..., None] >= 0.70) & (np.abs(mid) >= 0.75)
    score = np.where(early, mid, late)
    return choice, early, mid, score


def check(raw, ep):
    z = raw["logits"]
    if (
        z.shape != (4, 3, 128, 8, 8)
        or raw["progress"].shape != z.shape
        or raw["counter"].shape != z.shape[1:]
    ):
        raise ValueError("Unexpected device trace")
    for key in ("logits", "progress", "counter", "score", "mid"):
        if not np.isfinite(raw[key]).all():
            raise ValueError("Nonfinite trace")
    np.testing.assert_allclose(z[:3], ep["cpuLogits"], rtol=1e-5, atol=3e-5)
    np.testing.assert_array_equal(z[2], z[3])
    np.testing.assert_array_equal(z[2], raw["progress"][-1])
    np.testing.assert_array_equal(ep["order"], raw["order"])
    sigmoid = 1 / (1 + np.exp(-z.astype(np.float64)))
    exact = ep["analytical"]
    prob = np.stack(
        [sigmoid[0], sigmoid[1], sigmoid[2], exact[0], sigmoid[3], exact[1]], axis=2
    ).reshape(3, 128, 6, 64)
    choice, early, mid, score = combine(prob, raw["pair"])
    pred = (score > 0).astype(np.int64)
    for key, derived in (
        ("early", early),
        ("pred", pred),
        ("mid", mid),
        ("score", score),
    ):
        np.testing.assert_array_equal(raw[key], derived[1, 0])
    tokens = raw["lengths"].transpose(0, 2, 1)[np.arange(64), choice[1, 0]]
    np.testing.assert_array_equal(tokens, raw["tokens"])
    return {
        "choice": choice,
        "pred": pred,
        "earlyCount": early.sum((-2, -1)),
        "cpuChanges": ((z[:3] > 0) != (ep["cpuLogits"] > 0)).sum((2, 3, 4)),
        "maxError": np.abs(z[:3] - ep["cpuLogits"]).max((2, 3, 4)),
        "flipped": ((z[2] > 0) != (raw["counter"] > 0)).sum((1, 2, 3)),
        "added": ((z[2] > 0) != (raw["progress"][0] > 0)).sum((1, 2, 3)),
    }


def report():
    ep = data.read(8974)
    results = [check(data.read(n), ep) for n in (8975, 8976)]
    return {
        "run": 8977,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8973, 8977)],
        "layout": "Backbone, regime, world, path, policy, report. No truth. Exact equality of logits against external, last update and recomposed mixed world zero mid, scores, tokens, early exits and decisions. CPU vs accelerator sign changes and maximum absolute error. Flipped and added count aligned decisions changed by a flipped first answer and all new observations respectively.",
    }, {k: np.stack([r[k] for r in results]) for k in results[0]}


if __name__ == "__main__":
    data.io.save(data.file(8977, "policy"), *report())
