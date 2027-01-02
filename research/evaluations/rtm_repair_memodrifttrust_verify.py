"""R8118. Reconstruct each event and its 32-state inference before grading."""

import numpy as np
import rtm_repair_memodrifttrust_policy as p
from rtm_repair_memodrifttrust_replay import replay


def gaps(s, x):
    rival = []
    for m in range(2):
        for indices in (range(9, 19), [1, 5], [2, 6]):
            rival.append(x[..., m, 0] - x[..., m, list(indices)].max(-1))
    return np.concatenate(
        (s[..., :1] - s[..., [2, 5, 4]], np.stack(rival, -1)), axis=-1
    )


def verify(d, y, h, z, *, env=None):
    initial, truth, reverse, flag, fault = p.generate() if env is None else env
    group = np.arange(128) // 4
    step = np.arange(24)
    old = d["keys"][256 + 16 * group[:, None], 4 + 2 * (step % 2)]
    exact = (truth >> (1 - step % 2)) & 1
    for expected, observed in (
        (initial, h["initial"]),
        (truth, z["truth"]),
        (reverse, z["reverse"]),
        (flag, h["flag"]),
        (fault, z["noise"]),
        (old ^ exact, h["archive"]),
        (exact ^ fault, h["obs"]),
        (np.where(step % 6 == 0, exact, -1), h["review"]),
    ):
        np.testing.assert_array_equal(expected, observed)
    paths = replay(h)
    correct = (paths == truth[..., None]).reshape(2, 32, 4, 24, 7).mean((2, 3))
    hit = np.empty((2, 32, 2, 19))
    target = d["target"][group[:, None], truth]
    for panel, m in np.ndindex(2, 2):
        actions = y["amount"][m, group[:, None], paths[panel, :, :, 0]]
        hit[panel, :, m] = (
            (actions == target[panel, ..., None]).all(2).reshape(32, 96, 19).mean(1)
        )
    state = correct.mean(1)
    rate = hit.mean(1)
    delta = gaps(state[1], rate[1])
    rng = np.random.default_rng(811602)
    block = []
    for _ in range(64):
        take = rng.integers(32, size=(64, 32))
        block.append(gaps(correct[1, take].mean(1), hit[1, take].mean(1)))
    interval = np.quantile(np.vstack(block), [0.025, 0.975], axis=0).T
    passed = (delta >= [0.01] * 3 + [0.02] * 6) & (interval[:, 0] > 0)
    improved = passed[:3].all()
    rejected = ((paths[..., 0] >> (1 - step % 2)) & 1) != h["obs"]
    counts = np.stack(
        [
            x.sum((1, 2))
            for x in (
                rejected,
                rejected & fault.astype(bool),
                rejected[:, :, :-2],
                rejected[:, :, :-2] & ~rejected[:, :, 2:],
            )
        ],
        1,
    )
    interpret = np.stack(
        [
            ((h["belief"][:, :, sl] > 0.5 + 1e-12) == reverse[:, :, sl, None]).mean(
                (1, 2)
            )
            for sl in (slice(12), slice(12, None))
        ],
        1,
    )
    expected = {
        "state": state,
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "improved": np.asarray(improved),
        "internal": improved & passed[3:].reshape(2, 3).all(1),
        "ignore": counts,
        "interpret": interpret,
    }
    for k, v in expected.items():
        if np.asarray(z[k]).shape != v.shape:
            raise ValueError(k)
        np.testing.assert_allclose(
            z[k], v, rtol=0, atol=1e-12, equal_nan=False, err_msg=k
        )
    return expected


def report(*, save=False):
    d = p.io.load(p.source.DEST, p.PINS[8104])
    y = p.io.load(p.source.file(8107, "policy"), p.PINS[8107])
    h = p.io.load(p.DEST, p.PINS[8116])
    z = p.io.load(p.file(8117, "score"), p.PINS[8117])
    result = verify(d, y, h, z)
    meta = {
        "run": 8118,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8104, 8107, 8116, 8117)],
        "layout": "Replay all before-review decisions via transition matrices. Validate true, faulty and delayed readings and action comparisons at provider level.",
    }
    if save:
        p.io.save(p.file(8118, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
