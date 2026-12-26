"""R8938. Lock all direction and confidence combinations before reading new outcomes."""

import numpy as np
import rtm_repair_memodayanchorread_data as prior
import rtm_repair_memodayimpact_data as data
from rtm_repair_memodayanchorread_policy import _check_gate
from rtm_repair_memodaythin_policy import _array, _close


def panel(weights, reference, raw):
    """Decode interventions and compute both controls using untouched rows."""
    if weights.shape != (3,) or not ((weights > 0.5) & (weights <= 1)).all():
        raise ValueError("Expected three finite confidence levels above chance")
    plain = _array(raw, "plain", (64, 4, 2))
    _close(plain, reference, "standalone report scores")
    p = np.stack((1 - weights, weights), axis=1).reshape(6, 1, 1)
    shape = (6, 64, 4)
    stored = _array(raw, "interventionP", shape)
    _close(stored, p, "recovered trust")
    _check_gate(raw, "intervention", (True,) * 6)
    right = _array(raw, "interventionRight", shape)
    left = _array(raw, "interventionLeft", shape)
    score = _array(raw, "interventionScore", shape)
    np.testing.assert_array_equal(score, np.where(stored > 0.5, right, left))
    # Both the inactive row and every unedited row must retain their old readout.
    edit = raw["interventionGate"].astype(bool)
    for i, values in enumerate((left, right)):
        keep = ~edit | ((stored > 0.5) != i)
        _close(
            values[keep], np.broadcast_to(plain[..., i], shape)[keep], "unmodified rows"
        )
    for key in ("interventionA", "interventionB"):
        x = raw[key]
        _close(x, x[:1], "fixed middle report scores")
    a, b = plain.astype(np.float32).transpose(2, 0, 1)
    prob = p.astype(np.float32)
    skip = np.where(prob > 0.5, b, a)
    late = (1 - prob) * a + prob * b
    return (np.stack((score, skip, late)) > 0).astype(np.int64).reshape(3, 3, 2, 64, 4)


def replay(pred, ep, old, opposite):
    group, choice = ep["group"], ep["choice"]
    index = np.arange(64)
    observed = pred[:, group, choice, index, :]
    reversed_own = pred[0, group, 1 - choice, index, :]
    return np.r_[(observed == old).sum((1, 2)), (reversed_own == opposite).sum()]


def report():
    obs = data.read(8934)
    ep, old = prior.read(8928), prior.read(8931)
    preds, checks = [], []
    for m, n in enumerate((8936, 8937)):
        pred = panel(obs["weights"], obs["plain"][m], data.read(n))
        preds.append(pred)
        checks.append(
            replay(pred, ep, old["pred"][m, [3, 4, 2]], old["intervention"][m, 1])
        )
    checks = np.stack(checks)
    return {
        "run": 8938,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8928, 8931, 8934, 8936, 8937)],
        "arms": data.ARMS,
        "layout": (
            "Blind potential decisions by model, reader (conditional, skip, late), "
            "confidence class, direction, policy, request. Replay matches out of 256 "
            "for the three readers under the old assignment then conditional with "
            "the old direction reversed. Primary replication requires all 256 "
            "conditional matches per backbone."
        ),
    }, {
        "pred": np.stack(preds),
        "observedMatch": checks,
        "replicated": checks[:, 0] == 256,
    }


if __name__ == "__main__":
    data.io.save(data.file(8938, "policy"), *report())
