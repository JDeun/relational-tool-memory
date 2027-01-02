"""Learn when the auxiliary channel echoes the input using paired interventions."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_birchhilldove as mixture
import rtm_repair_memodaydory_bluevallelark as sensors
import rtm_repair_memodaydory_cedarisleauk as head
from rtm_repair_memodaydory_willowdawntern import stream

SEEDS = range(207301001, 207301005)


def matrix(tags):
    left = 0.10 + 0.8 * tags
    return np.column_stack((left, 1.0 - left, np.full(len(tags), 0.5)))


def world(seed, n):
    rng = stream(seed, 23)
    old = int(rng.integers(12))
    other = (old + int(rng.integers(1, 6))) % 6 + 6 * int(rng.integers(2))
    mode = int(rng.integers(4))
    now = (old, (old + 6) % 12, other, 12)[mode]
    tags = stream(seed, 24).integers(2, size=(n, 6))
    copied = stream(seed, 25).random(n) < matrix(tags)[:, now]

    def factory(z, typ, flag, ans, regime):
        port = sensors.switch(z, typ, flag, ans, regime)

        def current(idx, actions):
            use = (actions == 1) & copied[idx]
            out = np.empty(len(idx), bool)
            out[use] = flag[idx[use]]
            out[~use] = port(idx[~use], actions[~use])
            return out

        return current

    # A calibration record holds its response fixed under both settings unless it copies.
    def calibration(size, key, truth):
        rng = stream(seed, key)
        backup = rng.integers(2, size=size)
        response = rng.random(size)
        used = np.zeros(size, np.uint8)

        def ask(j, row, bit):
            if used[j] & (1 << bit):
                raise ValueError("duplicate")
            used[j] |= 1 << bit
            prob = matrix(row[None, :])[0, truth]
            return bit if response[j] < prob else int(backup[j])

        return ask

    def check(past, pred):
        return [
            *(int(mode == j) for j in range(4)),
            int(past.argmax() == old),
            int(pred.argmax() == now),
            int(
                np.rint(
                    1.0e6 * np.square(matrix(tags) @ pred - matrix(tags)[:, now]).sum()
                )
            ),
        ]

    return tags, factory, calibration(64, 26, old), calibration(8, 27, now), check


def historical(seed):
    return stream(seed, 28).integers(2, size=(64, 6))


def settings(seed):
    return stream(seed, 29).integers(2, size=(8, 6))


def listen(ask, j, row):
    first = ask(j, row, 0)
    second = ask(j, row, 1)
    return int(first != second)


def record(X, ask):
    return np.array([listen(ask, j, x) for j, x in enumerate(X)])


def add(w, M, y):
    out = w * np.where(y, M, 1.0 - M)
    return out / out.sum()


def infer(tags, answers, start):
    w = start
    for row, obs in zip(matrix(tags), answers, strict=True):
        w = add(w, row, obs)
    return w


def refit(tags, answers, start):
    mat = matrix(tags)
    out = start * np.where(answers[:, None], mat, 1.0 - mat).prod(0)
    return out / out.sum()


def sample(seed, start, ask):
    X = settings(seed)
    return X, record(X, ask)


def reviewed(seed, askold, asknew, select=sample):
    flat = np.full(13, 1.0 / 13)
    past = historical(seed)
    history = record(past, askold)
    old = infer(past, history, flat)
    initial = 0.6 * old + 0.4 * flat
    X, y = select(seed, initial, asknew)
    posterior = infer(X, y, initial)
    external = refit(X, y, 0.6 * refit(past, history, flat) + 0.4 * flat)
    np.testing.assert_allclose(posterior, external, atol=1.0e-13, rtol=0.0)
    return (
        old,
        posterior,
        {"stale": old, "refresh": infer(X, y, flat), "externalfit": external},
        X,
        y,
    )


def response(u, flag, copy, r):
    a = copy * flag + (1.0 - copy) * r
    b = copy * flag + (1.0 - copy) * (1.0 - r)
    p = u * a + (1.0 - u) * b
    yes = np.divide(u * a, p, out=u.copy(), where=p > 0)
    no = np.divide(u * (1.0 - a), 1.0 - p, out=u.copy(), where=p < 1)
    return p, no, yes


def trial(seed, k, trained, r, n=256, select=sample, tape=None):
    tags, device, oldport, newport, judge = world(seed, 2 * n)
    old, posterior, ctrl, X, y = reviewed(seed, oldport, newport, select)
    copy = matrix(tags) @ posterior

    def policy(x, kind, u):
        return [*head.prior(x, kind, u), response(u, x.task.flag, copy, r)]

    take = head.observe

    def observe(x, kind, req, v, op, wt, views, fun, call):
        up, alt, stat, ids, acts, reply = take(
            x, kind, req, v, op, wt, views, fun, call
        )
        mask = acts == 1
        use = ids[mask]
        values = {key: matrix(tags) @ w for key, w in ctrl.items()}
        values["naive"] = np.zeros(len(tags))
        for key, w in values.items():
            no, yes = response(v.u, x.task.flag, w, r)[1:]
            alt[key] = up.copy()
            alt[key][use] = np.where(reply[mask], yes[use], no[use])
        np.testing.assert_allclose(up, alt["externalfit"], rtol=0.0, atol=1.0e-12)
        return up, alt, stat, ids, acts, reply

    with patch.object(head, "observe", observe):
        out = head.run(
            seed,
            k,
            trained,
            n,
            device,
            policy,
            sensors.audit,
            mixture.controller(True),
            tape,
        )
    info = out["info"]
    assert not any(info["safeexternalfit"])
    info["echo"] = [
        *judge(old, posterior),
        len(tags),
        128,
        2 * len(y),
        int(y.sum()),
        int((np.unique(X, axis=0)).shape[0]),
    ]
    return out


def batch(seed):
    trained = head.a.c.fit(seed + 50)
    rate = sensors.learn(seed)
    return [
        list(head.d.WIDTH),
        [trial(seed + 100 * k, k, trained, rate) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
