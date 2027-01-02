"""Isolate the lag versus phase and orientation information after transition one."""

import json

import numpy as np
import rtm_repair_memodaydory_cedarchalkfinch as e
from rtm_repair_memodaydory_cedarchalkfinch import a, b, f, g, h, u

SEEDS = range(259101001, 259101013)
ARMS = (*h.BASE, "full", "lag", "heading", "short")


def conditional(state, signs, channel, kind):
    mass = channel @ u.mode(state)
    post = (
        state[None] * channel[:, None, None, None, :] / mass[:, None, None, None, None]
    )
    joint = b.advance(post.sum(-1), len(signs) + 1)
    sign = b.advance(post[..., 1] - post[..., 0], len(signs) + 1)
    axes = {"lag": (1, 3), "heading": (2,), "none": (1, 2, 3)}[kind]
    denom = joint.sum(axes, keepdims=True)
    output = []
    for bit in (0, 1):
        signed = sign * (1 - 2 * u.rates(signs + [bit])[:, :, 0])
        top = signed.sum(axes, keepdims=True)
        mean = np.divide(top, denom, out=np.zeros_like(top), where=denom > 0)
        output.append(joint * mean)
    return np.stack(output)


def partial(state, signs, channel, limit, kind):
    components = conditional(state, signs, channel, kind)
    return 0.5 * (
        1
        + np.stack(
            [e.future(z, 0.0, signs, limit)[:, i] for i, z in enumerate(components)],
            axis=1,
        )
    )


def choose(state, signs, curve, tabs, bits, pool, kind):
    limit = min(3, 23 - len(signs))
    if not limit:
        return 0, {}
    mass = tabs[0].sum(2) @ u.mode(state)
    channel = tabs[0].sum(2)
    if kind == "full":
        p = np.stack(list(b.forecast(state, signs, channel, limit)))
    elif kind in ("lag", "heading"):
        p = partial(state, signs, channel, limit, kind)
        ref = next(b.forecast(state, signs, channel, 1))
        assert np.max(abs(p[0] - ref)) < 1e-12
    else:
        p = e.reduce(state, signs, channel, limit, kind == "none")
    return f.rank(e.value(p, mass, curve)[list(bits[:2])]), {}


def validate(seed, k, counts, curves, widths):
    selectors = [
        lambda *args, name=name: choose(*args, name)
        for name in ("retain", "none", "full", "lag", "heading")
    ]
    traces = [h.collect(seed, 4, k, counts, curves, s) for s in [*selectors, b.myopic]]
    logs = h.sessions(traces, widths, ARMS[len(h.BASE) :])
    for frames in zip(*logs, strict=True):
        base, _, full, *_ = frames
        assert base[0][2] == full[0][2] and np.array_equal(base[0][7], full[0][7])
        assert base[1]["same"] == full[1]["full"]
        assert all(
            r[0][0].options[r[0][2]].cell == base[0][0].options[base[0][2]].cell
            for r in frames
        )
    return g.compare(logs, ARMS, "analytic", seed, k)


def batch(seed):
    params = h.d.fit(seed)
    return [validate(seed, k, *params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
