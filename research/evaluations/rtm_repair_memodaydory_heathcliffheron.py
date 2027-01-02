"""Learn noisy check reliability without labels for the two latent environments."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_greyridgewagtail as f
import rtm_repair_memodaydory_plainsnowfinch as a
from rtm_repair_memodaydory_plainsnowfinch import q

SEEDS = range(160501001, 160501005)


class Model(NamedTuple):
    rate: float
    table: np.ndarray


def posterior(rate, log):
    return 1 / (1 + np.exp(-a.evidence(log).sum(0) * np.log(rate / (1 - rate))))


class Session:
    def __init__(self, rng, n, k):
        env = rng.integers(2, size=2 * n) if k not in (1, 2) else np.full(2 * n, k - 1)
        err = 0.35 if k == 3 else 0.2
        self.past = a.Past(rng, env, 8, err)
        if k == 5:
            tail = a.Past(rng, 1 - env, 4, err)
            for key in ("flag", "_copy", "_fixed", "coin"):
                getattr(self.past, key)[4:] = getattr(tail, key)
        self._type, self.flag, self.ans = a.natural(rng, env ^ (k in (4, 5)), err)
        self.known = k == 7
        if self.known:
            self.flag = self._type.copy()

    def target(self, world):
        x = world.x
        return np.where(self._type, world.answer, np.where(x.mode, x.right, x.left))


def fit(seed, n=8192):
    t = Session(np.random.default_rng(seed + 2000), n, 0)
    log = t.past.run("flip")
    z = a.evidence(log)
    cov = ((z.sum(0) ** 2 - 8) / 56).mean()
    rate = float((1 + np.sqrt(np.clip(cov, 1.0e-4, 0.99))) / 2)
    p = posterior(rate, log)
    val = (t.flag == t._type).astype(float)
    mat = np.column_stack([1 - p, p])
    rows = []
    for i in (0, 1):
        keep = (t.flag != t.ans) == i
        x = mat[keep]
        rows.append(np.clip(np.linalg.solve(x.T @ x, x.T @ val[keep]), 0, 1))
    assert t.past.calls == 16 * n
    return Model(rate, np.stack(rows))


def u(t, model, p):
    if t.known:
        return t.flag.astype(float)
    row = model.table[(t.flag != t.ans).astype(int)]
    match = row[:, 0] * (1 - p) + row[:, 1] * p
    return np.where(t.flag, match, 1 - match)


def trial(seed, k, trained, n=2048):
    model, source, gain = trained
    rng = np.random.default_rng(seed)
    t = Session(rng, n, k)
    world = q.World(rng, n, 3 if k == 6 else 0)
    x = world.x
    r = q.margin(source, world.record(), x)
    log = t.past.run("flip")
    p = posterior(model.rate, log)
    weights = {
        key: u(t, model, v)
        for key, v in {
            "memory": p,
            "remove": 0.5,
            "invert": 1 - p,
            "copy": 1,
            "independent": 0,
            "stay": posterior(model.rate, t.past.run("stay")),
            "random": posterior(model.rate, t.past.run("random")),
        }.items()
    }
    z = weights["memory"]
    pred = {key: f.layer(x, r, v, gain).argmax(1) for key, v in weights.items()}
    pred["direct"] = f.direct(x, r, z, gain)
    pred["neutral"] = f.direct(x, r * 0, z, gain)
    ref = (
        t.flag.astype(float)
        if t.known
        else a.tool_prob(t.flag, t.ans, a.posterior(a.evidence(log).sum(0)))
    )
    pred["truth"] = f.direct(x, r, ref, f.EXACT)
    np.testing.assert_array_equal(pred["memory"], pred["direct"])
    np.testing.assert_array_equal(pred["stay"], pred["remove"])
    assert t.past.calls == 48 * n and world.calls == 16 * n
    y = t.target(world)
    if t.known:
        for v in pred.values():
            np.testing.assert_array_equal(v[t._type == 0], y[t._type == 0])
    err = float(abs(a.posterior(a.evidence(log).sum(0)) - posterior(0.74, log)).max())
    assert err < 2e-12
    return a.report(
        y,
        t._type,
        pred,
        error=err,
        changed=int((pred["memory"] != pred["remove"]).sum()),
        conflict=int((t.flag != t.ans).sum()),
    )


def batch(seed):
    m = fit(seed)
    source = q.fit(seed)
    gain = f.fit_gain(source, seed)
    return [
        [m.rate, m.table.tolist(), source, gain],
        [trial(seed + 100 * k, k, (m, source, gain)) for k in a.CASES],
    ]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
