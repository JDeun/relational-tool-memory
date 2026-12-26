"""R8439. Audit hypothetical paths, two actual probes, matched futures and scores."""

from itertools import product

import numpy as np
import rtm_repair_memodaytree_data as data
from rtm_repair_memodaytree_check import verify
from rtm_repair_memodaytree_recount import recount


def worlds(n):
    rng = np.random.default_rng(843401)
    catalog = rng.integers(4, size=(n, 4, 8))
    original = rng.integers(4, size=n)
    exception = rng.integers(4, size=(n, 8)) == 0
    baseline = catalog[np.arange(n), original]
    history = (baseline + exception * rng.integers(1, 4, size=(n, 8))) % 4
    switch = (original + rng.integers(1, 4, size=n)) % 4
    revised = catalog[np.arange(n), switch]
    return (
        catalog,
        history,
        exception,
        np.stack(
            [baseline, history, revised, np.where(exception, history, revised)], axis=1
        ),
    )


def check_live(raw):
    source = raw["logits"].reshape(-1, 3, 4)[raw["check"]]
    live = np.abs(raw["live"] - source[:, :2]).max((0, 2))
    repair = np.abs(raw["restore"] - source[:, 0]).max()
    control = raw["control"]
    if (
        max(*live, repair, control[:, 0].max()) > 0.003
        or np.any(raw["norm"] <= 0)
        or control.shape != (120, 4)
        or not np.isfinite(control).all()
    ):
        raise AssertionError("Live edit, restore or disabled drift")
    return np.r_[
        live,
        repair,
        control[:, 0].max(),
        (raw["stale"].argmax(-1) != source[:, 0].argmax(-1)).sum(),
        (raw["restore"].argmax(-1) != source[:, 0].argmax(-1)).sum(),
        (control[:, 2] != control[:, 3]).sum(),
        (raw["live"].argmax(-1) != source[:, :2].argmax(-1)).sum(),
    ]


def check(d, plan, score):
    n = len(d["item"])
    a, h, exceptions, days = worlds(n)
    np.testing.assert_array_equal(a, d["a"])
    np.testing.assert_array_equal(h, d["h"])
    np.testing.assert_array_equal(
        np.bincount(d["korean"] * 4 + d["item"] - 4), np.full(8, n // 8)
    )
    row = np.arange(n)
    item = d["item"]
    target = days[row, :, item]
    special = exceptions[row, item]
    np.testing.assert_array_equal(score["target"], target)
    np.testing.assert_array_equal(score["exception"], special)
    codes = np.array([c for c in product(range(4), repeat=4) if c[0] != c[2]])
    checks = []
    for model in range(2):
        raw = data.read(8435 + model)
        np.testing.assert_array_equal(raw["codes"], codes)
        pred = np.zeros((n, 4, 4, 4, 4, 3), dtype=np.int64)
        for j, (i, r, k, s) in enumerate(codes):
            pred[:, i, r, k, s] = raw["logits"][:, j].argmax(-1)
        p = {k: x[model] for k, x in plan.items()}
        np.testing.assert_array_equal(p["predictions"], pred)
        np.testing.assert_array_equal(p["off"], raw["off"].argmax(-1))
        verify(a, h, item, pred, p)
        for fork, arm in product(range(4), range(5)):
            i = p["first"][:, arm]
            r = days[row, fork, i]
            j = p["second"][row, arm, r]
            s = days[row, fork, j]
            idx = (model, slice(None), fork, arm)
            np.testing.assert_array_equal(score["probes"][idx], np.column_stack([i, j]))
            np.testing.assert_array_equal(
                score["replies"][idx], np.column_stack([r, s])
            )
            ix = (row, i, r, j, s)
            forecast = np.column_stack(
                [pred[ix], p["best"][ix], h[row, item], p["off"]]
            )
            np.testing.assert_array_equal(score["choice"][idx], forecast)
        checks.append(check_live(raw))
    recount(score["choice"], target, special, score)
    return np.stack(checks)


def expectation(d, plan):
    """Integrate all 32 worlds under the declared law with each plan fixed."""
    a, h, item = d["a"], d["h"], d["item"]
    n = len(a)
    row = np.arange(n)
    num = np.zeros((2, n, 5, 6), dtype=np.int64)
    mass = np.zeros(n, dtype=np.int64)
    for before, now, retain in product(range(4), range(4), range(2)):
        matches = a[:, before] == h
        weight = 9 ** matches.sum(-1) * (3 if before == now else 1)
        mass += weight
        days = np.where((~matches) & bool(retain), h, a[:, now])
        y = days[row, item]
        for m in range(2):
            i = plan["first"][m]
            r = days[row[:, None], i]
            j = np.take_along_axis(plan["second"][m], r[..., None], axis=-1)[..., 0]
            s = days[row[:, None], j]
            ix = (m, row[:, None], i, r, j, s)
            num[m, :, :, :3] += weight[:, None, None] * (
                plan["predictions"][ix] == y[:, None, None]
            )
            num[m, :, :, 3] += weight[:, None] * (plan["best"][ix] == y[:, None])
            num[m, :, :, 4] += (weight * (h[row, item] == y))[:, None]
            num[m, :, :, 5] += (weight * (plan["off"][m] == y))[:, None]
    expected = num / mass[None, :, None, None]
    for p, arm in enumerate((3, 3, 0, 1, 2)):
        np.testing.assert_allclose(
            expected[:, :, p, arm], plan["value"][:, :, p], atol=1e-13, rtol=0
        )
        if (
            p
            and (expected[:, :, p : p + 1, arm] + 1e-13 < expected[:, :, :, arm]).any()
        ):
            raise AssertionError("A fixed reader has a better plan")
    if (expected[:, :, 1:2, 3:4] + 1e-13 < expected).any():
        raise AssertionError("Conditional upper bound violated")
    return expected


def report():
    d, plan, score = map(data.read, (8434, 8437, 8438))
    return {
        "run": 8439,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8434, 8439)],
        "layout": "Checked 32-world plans, actual SKU choices and delivered days, interventions and bootstrap grading. Checks: internal and external error, restoration and disabled drift, stale flips, restored flips, forced top-token changes, live/replay decision mismatches. Expected integrates 32 latent possibilities per observed history at every fixed plan and reader.",
    }, {
        "checks": check(d, plan, score),
        "expected": expectation(d, plan),
        "counts": score["counts"],
        "interval": score["interval"],
        "planning": score["planning"],
        "internal": score["internal"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8439, "verify"), *report())
