"""Learn a probe from resolved incidents. Only the chosen action reveals a test result."""

import json

import numpy as np
import rtm_repair_memodaydory_berryjay as g

SEEDS = range(65601001, 65601009)
DEPTH = (0, 1, 2, 4, 8)
BITS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


def resolved(o, z):
    actual = g.fire(z.rule, z.cause, o.x[:, 0] % 2, o.x[:, :2])
    return (actual ^ o.y[:, :2]) @ np.array([2, 1])


def pool(rng, n):
    panels = [g.panel(rng, i, n) for i in range(3)]

    def gather(j, cls):
        return cls(
            *(
                np.concatenate(cols)
                for cols in zip(*(p[j] for p in panels), strict=True)
            )
        )

    o = gather(0, g.View)
    z = g.Device(
        *(
            np.concatenate(cols)
            for cols in zip(*(p[1][:4] for p in panels), strict=True)
        ),
        panels[0][1].error,
    )
    return o, z


def feat(seq):
    b, k, _ = seq.shape
    if k == 0:
        return np.ones((b, 1))
    gap, service, bit = seq.transpose(2, 0, 1)
    sign = bit * 2.0 - 1
    dt = 1 + gap + 2 * service
    time = dt.cumsum(1)
    raw = np.stack((sign, gap, service, sign * gap, sign * service), 2).reshape(b, -1)
    avg = sign.mean(1)
    decay = (sign * np.exp(-time * 0.3)).sum(1)
    return np.column_stack(
        [np.ones(b), raw, avg, decay, abs(avg), abs(decay), sign[:, 0] * avg]
    )


def ridge(x, y, c=32):
    return np.linalg.solve(x.T @ x + c * np.eye(x.shape[1]), x.T @ y)


def norm(x, axis=-1):
    y = x.clip(min=0.0001)
    return y / y.sum(axis, keepdims=True)


def fit(rng, n=1024):
    o, z = pool(rng, n)
    a = rng.integers(2, size=len(o.x))
    y = g.probe(o, z, a)
    c = resolved(o, z)
    joint = np.eye(8)[4 * y + c]
    freq = np.full((2, 2, 4), 0.5)
    np.add.at(freq, (a, y, c), 1)
    freq /= freq.sum(1, keepdims=True)
    out = {}
    for k in DEPTH:
        x = feat(o.events[:, :k])
        weights = ridge(x, np.eye(4)[c])
        direct = np.stack([ridge(x[a == j], joint[a == j]) for j in range(2)])
        out[k] = (weights, direct, freq)
    return out


def infer(model, seq):
    x = feat(seq)
    weights, direct, freq = model[seq.shape[1]]
    p = norm(x @ weights)
    fact = p[:, None, None] * freq[None]
    a = np.einsum("bi,aij->baj", x, direct).reshape(len(x), 2, 2, 4)
    raw = norm(a, axis=(2, 3))
    return {"fact": fact, "direct": raw, "avg": 0.5 * (fact + raw)}


def quality(joint):
    return joint.max(3).sum(2)


def route(joint):
    return quality(joint).round(12).argmax(1)


def act(o, z, joint, force=None):
    a = route(joint) if force is None else np.full(len(o.x), force, int)
    s = joint[np.arange(len(a)), a]
    y = g.probe(o, z, a)
    q = s[np.arange(len(a)), y]
    return a, y, q / q.sum(1, keepdims=True)


def decide(p):
    return np.column_stack([p @ BITS > 0.5 + 1.0e-12, p.round(12).argmax(1)]).astype(
        int
    )


def scores(p, ref, action, c):
    truth = np.column_stack([BITS[c], c])
    hit = decide(p) == truth
    baseline = decide(ref)[:, 2] == c
    pair = hit[:, 2]
    loss = -np.log(p[np.arange(len(p)), c]).sum()
    return [
        *hit.sum(0).tolist(),
        int(action.sum()),
        int((pair & ~baseline).sum()),
        int((~pair & baseline).sum()),
        round(float(loss), 8),
    ]


def evaluate(rng, model, e, b=128):
    o, z = g.panel(rng, e, b)
    rows = []
    for k in DEPTH:
        joint = infer(model, o.events[:, :k])
        ref = joint["avg"].sum(2).mean(1)
        out = {name: act(o, z, v) for name, v in joint.items()}
        for i in (0, 1):
            out["ab"[i]] = act(o, z, joint["avg"], i)
        out["none"] = (np.zeros(b, int), None, ref)
        rows.append((ref, out))
    key = resolved(o, z)
    return [
        {name: scores(p, ref, a, key) for name, (a, _, p) in out.items()}
        for ref, out in rows
    ]


def study(seeds=SEEDS):
    def run(rng):
        m = fit(rng)
        return [evaluate(rng, m, i) for i in range(4)]

    return [run(np.random.default_rng(s)) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
