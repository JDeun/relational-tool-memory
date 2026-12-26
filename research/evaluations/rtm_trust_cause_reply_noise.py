"""R1710. Conditional recovery from a single reply under binary transmission noise."""

import numpy as np
import rtm_trust_cause_reply_full as full
import torch

seal, pairs = full.seal, full.trial.pairs
PATH = seal.root / "rtm-autoresearch-1710-noise.npz"
RATES = (0.0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5)
PRIMARY = 0.01
LOCK = "08aeb496098fa994500419773cd8c4c902f11da55bfacb9481446fca29ee0149"


def discount(q, seen, rate):
    assert 0 <= rate <= 0.5 and seen.shape == q.shape
    assert np.isfinite(q).all() and ((q[seen] > 0) & (q[seen] <= 1 + 1e-10)).all()
    return np.divide(rate, rate + (1 - 2 * rate) * q, out=np.zeros_like(q), where=seen)


def single(received, omitted, q, seen, rate):
    w = discount(q, seen, rate)
    return received + w[..., None, None] * (omitted - received)


def check(received, other, q, other_q, seen, rate):
    left = (1 - rate) * q[seen]
    right = rate * other_q[seen]
    prob = (left / (left + right))[:, None, None]
    return prob * received[seen] + (1 - prob) * other[seen]


def prepare():
    assert seal.sha(pairs.PATH) == full.trial.LOCK and seal.sha(full.PATH) == LOCK
    with np.load(pairs.PATH, allow_pickle=False) as f:
        z, q = f["joint"], f["weight"]
        seen = f["latest"] >= 0
        key = f["source"]
    assert str(key) == pairs.source.SOURCE and seen.shape == (256, 64)
    np.testing.assert_allclose(q.sum(0), seen.astype(float), atol=1e-10, rtol=0)
    p = []
    error = 0.0
    for i in range(2):
        rows = []
        for rate in RATES:
            pred = single(z[i], z[2], q[i], seen, rate)
            ref = check(z[i], z[1 - i], q[i], q[1 - i], seen, rate)
            error = max(error, float(np.abs(pred[seen] - ref).max()))
            np.testing.assert_array_equal(pred[~seen], z[i][~seen])
            np.testing.assert_allclose(pred.sum((-2, -1)), 1, rtol=0, atol=1e-10)
            assert pred.min() >= -1e-12 and error <= 1e-10
            rows.append(pred[..., 1].sum(-1))
        p.append(rows)
    tool = np.array(p).reshape(2, len(RATES), 8, 32, 64)
    with np.load(full.PATH, allow_pickle=False) as g:
        assert tuple(g["names"]) == full.ARMS
        np.testing.assert_array_equal(
            tool[:, 0], g["tool"][:, full.ARMS.index("no_relation")]
        )
    np.testing.assert_allclose(tool[0, -1], tool[1, -1], atol=1e-12, rtol=0)
    return {
        "source": key,
        "pairs": np.array(full.trial.LOCK),
        "full": np.array(LOCK),
        "rates": np.array(RATES),
        "primary": np.array(PRIMARY),
        "tool": tool,
        "error": np.array(error),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    pairs.base.save(doc, PATH)
    print(doc["error"])
