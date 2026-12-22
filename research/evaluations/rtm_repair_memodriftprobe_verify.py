"""R8112. Replay selected probes, forecast histories and both-quantity scores."""

import numpy as np
import rtm_repair_memodriftprobe_policy as p
from rtm_repair_memodriftprobe_replay import replay


def differences(x):
    live = x[..., 1, 3, :]
    return live[..., 0, None] - np.stack(
        (
            x[..., 1, 1, 0],
            x[..., 1, 2, 0],
            x[..., 0, 3, 0],
            live[..., 9:].max(-1),
            np.maximum(live[..., 1], live[..., 5]),
            np.maximum(live[..., 2], live[..., 6]),
        ),
        -1,
    )


def verify(d, y, h, z, *, world=None, seed=811002):
    initial, truth, regime, noise = p.generate() if world is None else world
    for a, b in (
        (z["truth"], truth),
        (z["regime"], regime),
        (z["noise"], noise),
        (h["initial"], initial),
    ):
        np.testing.assert_array_equal(a, b)
    out = replay(initial, h)
    choice, paths = out["choice"], out["paths"]
    group = np.arange(128) // 4
    actual = (truth[None] >> (1 - choice)) & 1
    fault = noise[np.arange(128)[:, None], np.arange(24), choice]
    old = d["keys"][256 + group[:, None] * 16, 4 + 2 * choice]
    np.testing.assert_array_equal(h["receipts"], actual ^ old)
    np.testing.assert_array_equal(h["obs"], actual ^ fault)
    reject = ((paths[..., 3] >> (1 - choice)) & 1) != h["obs"]
    # Reconstruct each decision separately and grade both requests together.
    per = np.empty((2, 32, 2, 4, 19), float)
    target = d["target"][group[:, None], truth]
    for m, j, a in np.ndindex(2, 2, 4):
        pred = y["amount"][m, group[:, None], paths[j, :, :, a]]
        correct = (pred == target[..., None]).all(2)
        per[m, :, j, a] = correct.reshape(32, 96, 19).mean(1)
    rate = per.mean(1)
    delta = differences(rate)
    draws = np.random.default_rng(seed).integers(32, size=(4096, 32))
    dist = []
    for indices in np.split(draws, 128):
        samples = per[:, indices].mean(axis=2)
        dist.append(differences(samples))
    ci = np.quantile(np.concatenate(dist, axis=1), [0.025, 0.975], axis=1).transpose(
        1, 2, 0
    )
    passed = (delta >= [0.03, 0.03, 0.01, 0.02, 0.02, 0.02]) & (ci[..., 0] > 0)
    result = {
        "byPair": per,
        "rate": rate,
        "delta": delta,
        "interval": ci,
        "improved": passed[:, :3].all(1),
        "internal": passed.all(1),
        "ignored": reject.sum((1, 2)),
        "rightIgnored": (reject & fault.astype(bool)).sum((1, 2)),
    }
    for k, v in result.items():
        if z[k].shape != v.shape or z[k].dtype.kind != v.dtype.kind:
            raise ValueError(k)
        np.testing.assert_allclose(
            z[k], v, rtol=0, atol=1e-12, equal_nan=False, err_msg=k
        )
    return result


def report(*, save=False):
    d = p.io.load(p.source.DEST, p.PINS[8104])
    y = p.io.load(p.source.file(8107, "policy"), p.PINS[8107])
    h = p.io.load(p.DEST, p.PINS[8110])
    z = p.io.load(p.file(8111, "score"), p.PINS[8111])
    result = verify(d, y, h, z)
    meta = {
        "run": 8112,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8104, 8107, 8110, 8111)],
        "layout": "Replay a 16-state cause and response chain from public receipts only, check actual and corrupted bits, then grade every paired action and resample all comparator families.",
    }
    if save:
        p.io.save(p.file(8112, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
