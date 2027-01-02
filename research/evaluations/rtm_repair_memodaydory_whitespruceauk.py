"""A corrected log and a fresh intervention after correction are different experiments."""

import json

import numpy as np
import rtm_repair_memodaydory_valleyirisjay as core
from rtm_repair_memodaydory_valleyirisjay import joint, ranked

SEEDS = range(209101001, 209101005)


def edited(obs):
    X, row, y = obs
    y = y.copy()
    y[288:304] *= -1
    return X, row, y


def counterfactual(s, k, R, F, M, prior):
    R0, F0, M0, _, ask, _ = core.circuit0(s, k)
    for x, y in zip((R, F, M), (R0, F0, M0), strict=True):
        np.testing.assert_array_equal(x, y)
    count = 0

    def altered(bits, rows):
        nonlocal count
        sign = ask(bits, rows)
        ix = np.arange(count, count + len(rows))
        count += len(rows)
        return np.where((ix >= 288) & (ix < 304), -sign, sign)

    result = core.acquire(s, R, F, M, altered, prior)
    assert count == 384
    return result[0]


def evolve(R, F, M, prior, obs, replay):
    tags = joint.c.b.augment(M)

    def fit(events):
        return ranked.ranked(F, tags, prior, joint.paired(R, tags, events))

    saved = fit(obs)
    changed = edited(obs)

    def same(x, y):
        for v, w in zip(x, y, strict=True):
            np.testing.assert_array_equal(v, w)

    undo = edited(changed)
    again = edited(undo)
    same(obs, undo)
    same(again, changed)
    first = fit(changed)
    recover = fit(undo)
    final = fit(again)
    same(recover, saved)
    same(final, first)
    result = {
        "editlog": first[0],
        "replan": fit(replay)[0],
        "restored": recover[0],
        "repeated": final[0],
        "prefix": fit(tuple(x[:288] for x in obs))[0],
    }
    return saved, result


def trial(seed, k, trained, rate, n=256):
    state = {}

    def acquire(s, R, F, M, ask, prior, policy):
        obs, held, stats = core.acquire(s, R, F, M, ask, prior, policy)
        state["replay"] = counterfactual(s, k, R, F, M, prior)
        return obs, held, stats

    def choose(s, j, R, F, M, obs, prior):
        z, m, fresh, alt, info = ranked.controller(True)(s, j, R, F, M, obs, prior)
        replay = state["replay"]
        saved, options = evolve(R, F, M, prior, obs, replay)
        np.testing.assert_array_equal(saved[0], z)
        np.testing.assert_array_equal(saved[1], m)
        alt.update(options)
        X, r, y = edited(obs)
        X0, r0, y0 = replay
        np.testing.assert_array_equal(r, r0)
        same = (X == X0).all(1)
        assert same[:304].all()
        np.testing.assert_array_equal(y[same], y0[same])
        info["revision"] = [
            int(np.count_nonzero(y[288:304])),
            int((~same).sum()),
            int((y != y0).sum()),
            int((z != alt["editlog"]).sum()),
            int((alt["editlog"] != alt["replan"]).sum()),
            384,
            384,
        ]
        return z, m, fresh, alt, info

    def extra(target, groups, pred, kw, record):
        np.testing.assert_array_equal(pred["restored"], pred["protected"])
        np.testing.assert_array_equal(pred["repeated"], pred["editlog"])
        record["compare"] = ["editlog", "replan", "prefix"]
        held = record["held"] & record["req"] & groups.astype(bool)
        info = kw["info"]
        change = pred["editlog"] != pred["replan"]
        info["revision"].extend(
            [
                int((pred["editlog"] != pred["protected"]).sum()),
                int(change.sum()),
                int((change & held).sum()),
                *core.delta(target, pred["replan"], pred["editlog"], held),
            ]
        )
        info["vsfixed"] = core.gate.plan.calib.paired(
            target, groups, pred, "replan", "editlog"
        )

    return core.independent(
        trained, rate, seed, k, n, "active", {}, True, acquire, choose, extra
    )


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
