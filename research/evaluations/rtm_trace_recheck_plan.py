"""R6076. Combine two frozen forecasts by their past predictive evidence."""

import numpy as np
import rtm_trace_recheck_feed as feed
import rtm_trace_return_plan as prior

PINS = feed.PINS
io = feed.io
ref = prior.old.audit.ref
DEST = feed.data.data.file(6076, "recheck-plan")
ARMS = (
    "adaptive",
    "joint",
    "uniformWake",
    "half",
    *prior.ARMS[2:],
    "uniformFormula",
    "adaptiveFormula",
    "halfFormula",
)


def update(k, c, t):
    # The normalization for AB/BA permutations cancels between hypotheses.
    logs, _ = ref._tables()
    cat = np.full((*k.shape[:2], 12), 2, np.int64)
    cat[..., :6] = k[..., np.arange(6) // 2] != np.arange(6) % 2
    log_likelihood = np.take_along_axis(logs[c[..., 0], c[..., 1]], cat, axis=-1)
    obs = np.exp(log_likelihood)
    evidence = []
    direct = []
    for uniform in (False, True):
        belief, p = ref.reference(k, c, t[:4], *t[4:], forget=uniform)
        direct.append(p)
        evidence.append(np.log((belief * obs).sum(-1)))
    difference = evidence[0] - evidence[1]
    odds = np.zeros_like(difference)
    for time in range(1, 24):
        odds[:, time] = 0.8 * odds[:, time - 1] + difference[:, time - 1]
    return 1 / (1 + np.exp(-odds)), np.stack(evidence), np.stack(direct)


def combine(rows, weight, uniform):
    joint, wake = rows[:2]
    paired = weight * joint + (1 - weight) * wake
    plain = rows[5]
    formula = weight * plain + (1 - weight) * uniform
    return np.stack(
        [
            paired,
            joint,
            wake,
            (joint + wake) * 0.5,
            *rows[2:],
            uniform,
            formula,
            (plain + uniform) * 0.5,
        ]
    )


def report():
    _, k, c = feed.held(io.load(feed.data.DEST, PINS[6039]))
    forecasts = prior.forecasts(feed, k, c, 6074, "recheck", 6073)
    output = []
    weights = []
    log_evidence = []
    for i, rows in enumerate(forecasts):
        params = prior.old.audit.archived(i)[0]["jointDynamics"]
        w, e, d = update(k, c, params)
        weights.append(w.reshape(4, feed.N, 24))
        log_evidence.append(e.reshape(2, 4, feed.N, 24))
        same, uniform = d[:, :, 16:].reshape(2, 4, feed.N, 8)
        np.testing.assert_allclose(same, rows[5], atol=1e-11, rtol=0)
        output.append(combine(rows, weights[-1][..., 16:], uniform))
    p = np.stack(output)
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid probability")
    for world in range(1, 4):
        np.testing.assert_array_equal(p[:, :, 0, :, 0], p[:, :, world, :, 0])
    return {
        "run": 6076,
        "registration": feed.REG,
        "sources": [PINS[n] for n in (6039, 6060, 6061, 6063, 6073, 6074, 6075)],
        "arms": ARMS,
        "worlds": feed.WORLDS,
        "threshold": prior.old.CUT,
        "layout": "Weights precede observations. Log evidence is computed after each completed group, old then uniform. Choices cover groups 17-24 only.",
    }, {
        "prob": p,
        "choice": p < prior.old.CUT,
        "weight": np.stack(weights),
        "logEvidence": np.stack(log_evidence),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
