"""Choose calibration commands for the next answer rather than parameter error."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_rosewillowauk as inv
from rtm_repair_memodaydory_rosewillowauk import active, echo, fast

SEEDS = range(208101001, 208101005)


def decision_setting(v, op, wt, req, S, refs, flip, M, f, r):
    public = fast.gate.g.public(v)
    parent = fast.gate.model.e.constrained(v, op, S, refs, wt, False)[0]
    free = req & (parent != public)
    ids = np.flatnonzero(np.repeat(free.reshape(-1, 2).any(1), 2))
    if not len(ids):
        return active.design
    view = fast.subset(v, ids)
    value = fast.gate.forecast(view, op, wt[:, ids], S, refs)
    u = view.u
    base = value(u)
    partner = base[np.arange(len(u)) ^ 1]
    p0, no0, yes0 = [s[ids] for s in flip]
    fixed = (p0 * value(yes0) + (1.0 - p0) * value(no0) - base) * partner
    command = 1.0 - f[ids]

    def benefit(w):
        rho = w @ M[ids].T
        a = rho * command + (1.0 - rho) * r
        b = rho * command + (1.0 - rho) * (1.0 - r)
        p = a * u + b * (1.0 - u)
        yes = u * a / p
        no = u * (1.0 - a) / (1.0 - p)
        gain = (p * value(yes) + (1.0 - p) * value(no) - base) * partner
        both = np.where(free[ids], np.maximum(fixed, gain) - 0.001, 0.0)
        return np.maximum(0.0, both.reshape(len(w), -1, 2).max(2)).sum(1)

    def choose(seed, start, ask):
        w = start
        X = []
        y = []
        for j in range(8):
            p = active.DESIGN @ w
            yes = w * active.DESIGN / p[:, None]
            no = w * (1.0 - active.DESIGN) / (1.0 - p[:, None])
            rewards = p * benefit(yes) + (1.0 - p) * benefit(no)
            close = np.flatnonzero(rewards >= rewards.max() - 1.0e-12)
            pos = close[active.reduce(w)[close].argmax()]
            X.append(active.ROWS[pos])
            y.append(echo.listen(ask, j, X[-1]))
            w = echo.add(w, active.DESIGN[pos], y[-1])
        return np.array(X), np.array(y)

    return choose


def trial(seed, k, trained, r, n=256):
    tags, device, old, new, check = inv.challenge(seed, 2 * n)
    M = echo.matrix(tags)
    info = {}
    raw = fast.gate.observe

    def exercise(x, kind, req, v, op, wt, views, policy, call):
        _, _, S, refs = views[0][0]
        flip = fast.gate.prior(x, kind, v.u)[0]
        setting = decision_setting(v, op, wt, req, S, refs, flip, M, x.task.flag, r)

        def choose(ports, select):
            _, _, past, present, _ = ports
            first, w, ctrl, X, y = echo.reviewed(seed, past, present, select)

            def calibrated(state):
                def policy(x, kind, u):
                    return [
                        *fast.gate.prior(x, kind, u),
                        inv.reverse(u, x.task.flag, M @ state, r),
                    ]

                return policy

            out = raw(x, kind, req, v, op, wt, views, calibrated(w), call)
            return first, w, ctrl, X, y, out

        with patch.object(
            fast.gate, "dispatch", fast.verified(info.setdefault("fusion", []))
        ):
            a, w, ctrl, X, y, out = choose((tags, device, old, new, check), setting)
        revised, alt, stat, idx, actions, reply = out
        info["primary"] = (a, w, X, y)
        base = {
            int(i): (int(j), int(z))
            for i, j, z in zip(idx, actions, reply, strict=True)
        }
        for label, select in [
            ("randomcheck", echo.sample),
            ("varcheck", active.design),
        ]:
            p, z, _, x0, y0, other = choose(inv.challenge(seed, 2 * n), select)
            np.testing.assert_array_equal(a, p)
            common = (X == x0).all(1)
            np.testing.assert_array_equal(y[common], y0[common])
            change, _, _, i, j, resp = other
            shared = 0
            for ix, act, obs in zip(i, j, resp, strict=True):
                if int(ix) in base and int(act) == base[int(ix)][0]:
                    assert int(obs) == base[int(ix)][1]
                    shared += 1
            alt[label] = change
            info[label] = (p, z, len(i), shared, int(common.sum()))
        use = idx[actions == 1]
        for name, state in ctrl.items():
            _, no, yes = inv.reverse(v.u, x.task.flag, M @ state, r)
            alt[name] = revised.copy()
            alt[name][use] = np.where(reply[actions == 1], yes[use], no[use])
        return revised, alt, stat, idx, actions, reply

    with patch.object(fast.gate, "observe", exercise):
        row = fast.gate.run(
            seed,
            k,
            trained,
            n,
            device,
            fast.sensor.predict(r),
            fast.sensor.audit,
            fast.ranked.controller(True),
        )
    record = row["info"]
    a, w, X, y = info["primary"]
    record["echo"] = [
        *check(a, w),
        len(tags),
        128,
        len(y) * 2,
        int(y.sum()),
        len(np.unique(X, axis=0)),
    ]
    record["fusion"] = info["fusion"]
    summary = []
    for key in ("randomcheck", "varcheck"):
        p, z, l, b, c = info[key]
        summary.extend([*check(p, z)[5:], l, b, c])
    record["calibration"] = summary
    assert not any(record["safeexternalfit"])
    return row


def batch(seed):
    trained = fast.gate.a.c.fit(seed + 50)
    r = fast.sensor.learn(seed)
    return [
        list(fast.gate.d.WIDTH),
        [trial(seed + 100 * k, k, trained, r) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
