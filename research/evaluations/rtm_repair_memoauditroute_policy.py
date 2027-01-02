"""R8197. Precommit receiver behavior for either report and for abstention."""

import numpy as np
import rtm_repair_memodispute_data as p
from rtm_repair_memodispute_direct import NAMES
from rtm_repair_memofollow_direct import direct
from rtm_repair_memofollow_features import basis

REG = "36fe813a3d938277d64807e0fc3bd3e4459e7676"
io, PINS = p.io, p.PINS
STRATEGIES = ("filter", "trust", "abstain", "veto", "recent")
READERS = ("slot", "off", *NAMES)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoauditroute-{label}.json"


DEST = file(8197, "policy")


def world(s, *, seed=819701):
    if s not in (0, 1):
        raise ValueError("Unknown environment")
    rng = np.random.default_rng(seed + s)
    transition = np.where(s == 0, 0.1, 0.2)
    quality = np.array([[0.9, 0.5, 0.1], [0.95, 0.55, 0.2]])[s]
    first = rng.integers(3, size=(32, 1))
    u = rng.random((32, 31))
    delta = (u < transition).astype(int) + (u < transition / 2).astype(int)
    state = np.cumsum(np.column_stack((first, delta)), axis=1) % 3
    prob = quality[state]
    audit = rng.random((32, 32)) < prob
    error = (rng.random((32, 32, 8)) >= prob[..., None]).reshape(-1)
    order = np.concatenate([rng.permutation(128) for _ in range(64)])
    return audit, order, error, state


def filter_source(audit):
    if audit.shape != (32, 32) or audit.dtype.kind != "b":
        raise ValueError("Expected independent check outcomes")
    rate = np.array([0.9, 0.5, 0.1])
    prior = np.full((32, 3), 1 / 3)
    expected = np.empty((32, 32))
    recent = np.empty_like(expected)
    for i in range(32):
        w = prior * np.where(audit[:, i, None], rate, 1 - rate)
        w /= w.sum(1, keepdims=True)
        expected[:, i] = w @ rate
        recent[:, i] = audit[:, max(0, i - 3) : i + 1].mean(1)
        prior = 0.05 + 0.85 * w

    def decision(x):
        return np.where(x >= 0.7 - 1e-12, 1, np.where(x <= 0.3 + 1e-12, 2, 0))

    use = decision(expected)
    return expected, np.stack(
        [use, np.ones_like(use), np.zeros_like(use), use == 1, decision(recent)], axis=2
    )


def before(d, x):
    f = basis(d["bits"])[128:]
    signs = (f[..., None] * np.array([1.0, -1.0])).reshape(128, 8, 8)
    margin = direct(x["emb"], d["bits"], d["train"])
    quality = np.einsum("ijk,ijn->ink", signs, margin) / 8
    diff = quality - quality.max(-1, keepdims=True)
    top = (diff >= -1e-12).argmax(-1)
    hard = np.take_along_axis(signs, top[:, None, :], axis=2)
    w = np.exp(8 * diff)
    soft = np.einsum("ijk,ink->ijn", signs, w / w.sum(-1, keepdims=True))
    mix = (f * x["coeff"][:, 0, None]).sum(-1)
    near = (f * x["nearest"][:, None]).sum(-1)
    return (
        np.concatenate(
            (
                mix[..., None],
                near[..., None],
                np.stack((hard, soft), -1).reshape(128, 8, 22),
            ),
            axis=2,
        )
        > 1e-12
    )


def table(a, base):
    if a.shape != (128, 2, 8, 33) or base.shape != (128, 8, 24):
        raise ValueError("Invalid readers")
    np.testing.assert_array_equal(a[:, 0, :, 6:9], a[:, 1, :, 6:9])
    reported = np.concatenate([a[..., :1], a[..., 8:]], axis=-1)
    blank = np.concatenate((a[:, 0, :, 6:7], a[:, 0, :, 8:9], base), axis=-1)
    return np.concatenate((blank[:, None], reported), axis=1)


def report():
    d = io.load(p.DEST, PINS[8191])
    a = io.load(p.file(8194, "policy"), PINS[8194])["actions"]
    actions = np.stack(
        [
            table(a[i], before(d, io.load(p.file(8192 + i, name), PINS[8192 + i])))
            for i, name in enumerate(p.MODELS)
        ]
    )
    rows = []
    for s in range(2):
        audit, order, _, _ = world(s)
        expected, gate = filter_source(audit.copy())
        rows.append(
            {"audit": audit, "order": order, "expected": expected, "gate": gate}
        )
    return {
        "run": 8197,
        "registration": REG,
        "sources": [PINS[i] for i in (8191, 8192, 8193, 8194)],
        "seeds": [819701, 819702],
        "strategies": STRATEGIES,
        "readers": READERS,
        "layout": "Gate chooses abstain, report, invert. Action table branches are abstain, reply zero, reply one. No target replies or hidden accuracy enter the gate.",
    }, dict(actions=actions, **{k: np.stack([v[k] for v in rows]) for k in rows[0]})


if __name__ == "__main__":
    io.save(DEST, *report())
