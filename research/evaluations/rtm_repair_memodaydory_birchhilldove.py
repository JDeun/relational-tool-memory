"""Cross a fixed 512-term projection with a full controller on the same device."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_bluevallelark as probe
from rtm_repair_memodaydory_cedarisleauk import a, d, rel

SEEDS = range(206901001, 206901005)


def retain(values, k=512):
    v = values.ravel()
    assert 0 < k <= len(v)
    boundary = np.partition(v, len(v) - k)[len(v) - k]
    above = np.flatnonzero(v > boundary)
    tie = np.flatnonzero(v == boundary)[: k - len(above)]
    return np.sort(np.concatenate([above, tie]))


def ranked(bits, tags, prior, levels, mode="small"):
    energy = sum(t[0] for t in levels) / 1.68
    energy[prior] += np.log(7.0)
    p = np.exp(energy - energy.max())
    p /= p.sum()
    if mode == "full":
        ids = np.arange(p.size)
    else:
        size = p * np.maximum(*[abs(left) + abs(right) for _, left, right in levels])
        if mode == "stable":
            ids = np.sort(np.argsort(-size.ravel(), kind="stable")[:512])
        else:
            assert mode == "small"
            ids = retain(size)
    row, ix = np.unravel_index(ids, p.shape)
    I = row * 42 + rel.joint.I[ix]
    J = row * 42 + rel.joint.J[ix]
    w = p[row, ix]
    coef = []
    for _, left, right in levels:
        m = 42 * len(p)
        c = np.bincount(I, w * left[row, ix], minlength=m) + np.bincount(
            J, w * right[row, ix], minlength=m
        )
        coef.append(c.reshape(-1, 42))
    slope = np.stack(coef)[tags.T.astype(int), np.arange(len(p))[:, None]].sum(0)
    return rel.net.apply(bits, slope), np.bincount(row, w, minlength=len(p))


def controller(limited):
    def choose(seed, k, R, F, meta, obs, prior):
        M = rel.joint.c.b.augment(meta)
        levels = rel.joint.paired(R, M, obs)
        small, mass = ranked(F, M, prior, levels)
        full, weight = ranked(F, M, prior, levels, "full")
        sparse, _, fresh, alt, extra = rel.choose(seed, k, R, F, meta, obs, prior)
        np.testing.assert_allclose(full, alt["paired"], rtol=0.0, atol=2.0e-12)
        del alt["paired"]
        alt["pursuit"] = sparse
        if limited:
            alt["paired"] = full
            return small, mass, fresh, alt, extra
        alt["cut"] = small
        return full, weight, fresh, alt, extra

    return choose


def shared(one, two):
    def pairs(data):
        return dict(zip(2 * data["ids"] + data["actions"], data["reply"], strict=True))

    p, q = pairs(one), pairs(two)
    same = p.keys() & q.keys()
    assert all(p[i] == q[i] for i in same)
    np.testing.assert_array_equal(one["request"], two["request"])
    return [
        len(p),
        len(q),
        len(same),
        len(p.keys() - same),
        len(q.keys() - same),
        int((one["pick"] != two["pick"]).sum()),
    ]


def trial(seed, k, trained, rate, n=256):
    first, second, cache = {}, {}, {}
    report = a.c.b.a.report

    def save(target, groups, pred, **kw):
        if "protected" in pred:
            cache.update(
                endfull=pred["protected"].copy(),
                crosscut=pred["cut"].copy(),
                crossthree=pred["pursuit"].copy(),
            )
        return report(target, groups, pred, **kw)

    with patch.object(a.c.b.a, "report", save):
        base = probe.trial(seed, k, trained, rate, n, controller(False), first)

    def compare(target, groups, pred, **kw):
        if "protected" in pred:
            pred.update(cache)
        return report(target, groups, pred, **kw)

    with patch.object(a.c.b.a, "report", compare):
        row = probe.trial(seed, k, trained, rate, n, controller(True), second)
    for key, new in [
        ("protected", "endfull"),
        ("cut", "crosscut"),
        ("pursuit", "crossthree"),
    ]:
        assert base["scores"][key][0] == row["scores"][new][0]
    np.testing.assert_array_equal(first["pick"], cache["endfull"])
    row["info"]["cross"] = (
        shared(first, second) + base["info"]["safecut"] + base["info"]["signals"][4:]
    )
    return row


def batch(seed):
    trained = a.c.fit(seed + 50)
    rate = probe.learn(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained, rate) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
