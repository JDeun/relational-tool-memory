"""R8115. Independently rebuild choices and re-evaluate all frozen decisions."""

import numpy as np
import rtm_repair_memodriftreview_policy as p
from rtm_repair_memodriftreview_replay import replay


def compare(state, actions):
    first = state[..., 1]
    rival = np.stack([first - state[..., 0], first - state[..., 2:].max(-1)], axis=-1)
    gaps = []
    for m in range(2):
        result = actions[..., m, :]
        for ids in (range(9, 19), [1, 5], [2, 6]):
            gaps.append(result[..., 0] - result[..., list(ids)].max(-1))
    return np.concatenate([rival, np.stack(gaps, -1)], -1)


def verify(d, y, h, z, *, env=None):
    initial, trajectory, error, fault = p.generate() if env is None else env
    group = np.arange(1024) // 32
    old = d["keys"][256 + 16 * group[:, None], np.array([4, 6, 4, 6])]
    bits = (trajectory >> np.array([1, 0, 1, 0])) & 1
    exact = bits[np.arange(len(bits))[:, None], h["pick"]]
    for actual, expected in (
        (h["initial"], initial),
        (h["error"], error),
        (h["obs"], bits ^ fault),
        (h["old"], old),
        (h["archive"], bits ^ old),
        (z["exact"], exact),
        (z["trajectory"], trajectory),
        (z["noise"], fault),
    ):
        np.testing.assert_array_equal(actual, expected)
    states = replay(h, exact, z["states"])
    correct = (states == trajectory[:, [-1]]).reshape(32, 32, 5).mean(1)
    decisions = np.zeros((32, 2, 5, 19))
    for g, m in np.ndindex(32, 2):
        portion = slice(32 * g, 32 * g + 32)
        target = d["target"][g, trajectory[portion, -1]]
        candidate = y["amount"][m, g, states[portion]]
        decisions[g, m] = (candidate == target[:, None, :, None]).all(2).mean(0)
    state = correct.mean(0)
    rate = decisions.mean(0)
    delta = compare(state, rate[:, 1])
    rng = np.random.default_rng(811303)
    dist = []
    for _ in range(64):
        ix = rng.integers(32, size=(64, 32))
        dist.append(compare(correct[ix].mean(1), decisions[:, :, 1][ix].mean(1)))
    ci = np.quantile(np.vstack(dist), [0.025, 0.975], axis=0).T
    passed = (delta >= [0.05] + [0.02] * 7) & (ci[:, 0] > 0)
    improved = passed[:2].all()
    expected = {
        "state": state,
        "rate": rate,
        "delta": delta,
        "interval": ci,
        "improved": np.asarray(improved),
        "internal": improved & passed[2:].reshape(2, 3).all(1),
    }
    for k, v in expected.items():
        if np.asarray(z[k]).shape != v.shape:
            raise ValueError(k)
        np.testing.assert_allclose(z[k], v, rtol=0, atol=1e-12, err_msg=k)
    return expected


def report(*, save=False):
    d = p.io.load(p.source.DEST, p.PINS[8104])
    y = p.io.load(p.source.file(8107, "policy"), p.PINS[8107])
    h = p.io.load(p.DEST, p.PINS[8113])
    z = p.io.load(p.file(8114, "score"), p.PINS[8114])
    result = verify(d, y, h, z)
    meta = {
        "run": 8115,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8104, 8107, 8113, 8114)],
        "layout": "Check possible true observation histories, condition on exactly one observed bit and verify paired decisions and all intervals.",
    }
    if save:
        p.io.save(p.file(8115, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
