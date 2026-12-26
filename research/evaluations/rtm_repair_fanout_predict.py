"""R6730. Read identical paid receipt streams with two 257-state filters."""

from time import perf_counter

import numpy as np
import rtm_repair_fanout_data as src
import rtm_repair_switchboard_policy as policy

io, PINS = src.io, src.PINS
DEST = src.file(6730, "predict")
TIME = 36


def prior():
    m = src.MAPS
    same = (m == src.IDENTITY).all(-1)
    axis = (m % 2 == src.IDENTITY % 2).all(-1)
    coupled = axis & (m[:, ::2] + 1 == m[:, 1::2]).all(-1)
    swap = axis & (m[:, :2] != m[:, 2:]).all(-1)
    groups = np.stack([coupled, swap, axis, ~same]) & ~same
    np.testing.assert_array_equal(groups.sum(1), [3, 3, 15, 255])
    structured = np.array([0.35, 0.35, 0.2, 0.1]) @ (
        groups / groups.sum(1, keepdims=True)
    )
    result = 0.115 * np.stack([groups[-1] / 255, structured])
    result[:, same] = 0.85
    return np.column_stack([result, [0.035, 0.035]])


def replay(seen, flip, reply, base):
    if (
        seen.dtype.kind not in "iu"
        or seen.shape[-1] != 4
        or flip.shape != reply.shape
        or flip.shape[1:] != seen.shape[:-1]
        or not np.isin(flip, [-1, 0, 1, 2, 3]).all()
        or not np.isin(reply, [0, 1]).all()
    ):
        raise ValueError("Invalid history")
    start = base[:, None, None, None, :]
    p = np.broadcast_to(start, (len(base), *flip.shape[:-1], 257))
    codes = []
    runner = []
    for t in range(flip.shape[-1]):
        x = seen[..., t, :]
        codes.append(policy.predict_joint(x, p, src.MAPS))
        runner.append(p.max(-1))
        obs = x ^ (flip[..., t, None] == np.arange(4))
        p = policy.update(
            p,
            start,
            obs[..., src.MAPS[:, t % 4]],
            reply[..., t],
        )
    return np.stack(codes, -2), np.stack(runner, -1), p


def predict(w):
    u = policy.policy(w["seen"], src.prev.receipt.observer(w, w["book"]))
    base = prior()
    flip = u["flip"][2]
    reply = u["reply"][2].copy()
    start = perf_counter()
    out, top, last = replay(w["seen"], flip, reply, base)
    elapsed = perf_counter() - start
    reply[..., TIME] ^= 1
    bad, _, _ = replay(w["seen"], flip, reply, base)
    answers = w["book"][np.arange(6)[:, None], w["variant"][..., TIME], 2 + TIME % 2]
    raw = u["raw"][2, ..., TIME]
    if not ((raw[..., None] == answers).sum(-1) == 1).all():
        raise ValueError("Bad receipt")
    reply[..., TIME] = raw == answers[..., 1]
    np.testing.assert_array_equal(reply, u["reply"][2])
    fixed, pt, q = replay(w["seen"], flip, reply, base)
    for a, b in (
        (out, fixed),
        (top, pt),
        (last, q),
        (bad[..., : TIME + 1, :], out[..., : TIME + 1, :]),
    ):
        np.testing.assert_array_equal(a, b)
    return {
        **u,
        "prior": base,
        "large": out,
        "bad": bad,
        "fixed": fixed,
        "peak": top,
        "last": last,
        "seconds": np.asarray(elapsed),
    }


def report():
    data = io.load(src.DEST, PINS[6729])
    rows = [predict(src.unpack(data, i)) for i in range(2)]
    return {
        "run": 6730,
        "registration": src.REG,
        "sources": [PINS[k] for k in (6722, 6729)],
        "layout": "Panel then R6722 layout for original readers. Large, bad, fixed use only policy 2 receipts, then filter (uniform, structured), scenario, library, path, time, service. Peak state probability per step. Last state after final receipt. Joint timing per panel is for both large filters on already acquired responses.",
    }, {k: np.stack([x[k] for x in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
