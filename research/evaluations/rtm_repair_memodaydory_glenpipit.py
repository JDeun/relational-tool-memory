"""Choose before seeing the new output. Score by integrating test and response noise."""

import json

import numpy as np
import rtm_repair_memodaydory_fernmerlin as f

SEEDS = range(64001001, 64001009)


def plan(h):
    batch, n, _ = h.shape
    arms, _ = f.predict(h)
    p = arms["both"]
    inc = np.eye(4 * n, dtype=int).reshape(4 * n, n, 4)
    new = (h[:, None] + inc).reshape(-1, n, 4)
    q = f.predict(new)[0]["both"].reshape(batch, n, 4, n, 4)
    mean = np.einsum("bik,bikjl->bijl", p, q)
    assert np.max(abs(mean - p[:, None])) < 1.0e-10
    gain = np.einsum("bik,bikj->bij", p, q.max(-1)) - p.max(-1)[:, None]
    assert gain.min() > -1.0e-10
    features = {
        "global_gain": gain.sum(-1),
        "own": gain.diagonal(axis1=1, axis2=2),
        "disagree": abs(arms["strict"] - arms["raw"]).sum(-1),
        "entropy": -(p * np.log(p)).sum(-1),
        "rare": -h.sum(2),
        "first": np.zeros((batch, n)),
    }
    policy = {k: v.round(12).argmax(1) for k, v in features.items()}
    return p, q, gain, policy


def correct(p, truth):
    y = f.decide(p)
    bits = truth @ f.B
    one = np.where(y[..., :2], bits, 1 - bits)
    pair = (truth * np.eye(4)[y[..., 2]]).sum(-1, keepdims=True)
    return np.concatenate((one, pair), -1)


def run(rng, spec, b=8, n=8):
    truth = f.world(rng, n, b, spec)
    h, x, y = f.collect(rng, truth, 16)
    p, q, gain, policy = plan(h)
    orig = correct(p, truth)
    row = np.arange(b)
    out = {}
    for name, index in {**policy, "copy": x[:, 0]}.items():
        weight = truth[row, index] if name != "copy" else np.eye(4)[y[:, 0]]
        post = correct(q[row, index], truth[:, None])
        delta = (weight[:, :, None, None] * post).sum(1) - orig
        pair = delta[:, :, 2]
        change = pair.sum(1)
        out[name] = (
            np.r_[
                delta.sum((0, 1)),
                change.sum() - pair[row, index].sum(),
                gain[row, index].sum(),
                (change > 1.0e-10).sum(),
                (change < -1.0e-10).sum(),
            ]
            .round(9)
            .tolist()
        )
    return out


def study(seeds=SEEDS):
    def trial(rng):
        return [run(rng, e) for e in f.CASES]

    return [trial(np.random.default_rng(i)) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
