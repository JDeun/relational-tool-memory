"""R5660. Corrupt and restore only the middle count of each fresh prediction."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_middle_flip as flip
import rtm_carry_online_budget_confirmation_source_signed as old

source, check, prev = old.source, old.check, old.prev
REG = old.REG
LOCK = "b8efebb1973a21c420e2ecc816a6225733b80ae9b6ce4f471607c032fdc0aea3"
DEST = check.ROOT / "rtm-autoresearch-5660-confirmation-source-recovery.json"
RAW = DEST.with_suffix(".npz")
CHANGED = ("predictionChanged", "probeChanged")


def report_delta(clean, wrong, change):
    if (
        clean.shape != (3, 2, 2, 64, 10, 3)
        or clean.shape != wrong.shape
        or change.shape != clean.shape[:-1] + (2,)
        or not all(np.isfinite(x).all() for x in (clean, wrong, change))
    ):
        raise ValueError("Expected paired loss and change tensors")
    np.testing.assert_array_equal(clean[..., 9, :], wrong[..., 9, :])
    np.testing.assert_array_equal(change[..., 9, :], 0)
    if not (
        (change[..., 0] >= change[..., 1])
        & (change[..., 1] >= 0)
        & (change[..., 0] <= 1 + 1e-12)
    ).all():
        raise ValueError("Wrong change mass")
    if np.any(np.abs(wrong[..., 2] - clean[..., 2]) > change[..., 1] + 1e-12):
        raise ArithmeticError("Net check rate exceeds changed decision mass")
    return {
        "corrupt": wrong.mean((0, 3)).tolist(),
        "extra": (wrong - clean).mean((0, 3)).tolist(),
        "change": change.mean((0, 3)).tolist(),
        "maxChange": change.max((0, 3)).tolist(),
    }


def evaluate(f, g, name, cost):
    clean = g[name + "_scores"]
    wrong = np.empty_like(clean)
    change = np.empty((*clean.shape[:-1], 2))
    params, pairs, laws = f["params"], f["pairs"], f["laws"]
    grid, actual = f["grid"], f["actual"]
    forecasts = f[name + "_predictions"]
    saved = g[name + "_index"]
    for j, e, n in np.ndindex(3, 2, 2):
        t = (j, e, n)
        p, rates = forecasts[j], params[t][:, 1:]
        index, _ = old.direction.estimate(p, pairs[e, n], rates)
        np.testing.assert_array_equal(index, saved[t])
        linear = old.direction.linear(grid, pairs[e, n], rates)
        full = old.policy(p, index, linear)
        corrupt, change[t] = flip.audit(grid, full, rates, laws[e], cost)
        wrong[t] = old.adjusted.score.evaluate(
            laws[e], corrupt, rates[:, None], actual, cost
        )
        a, b, c = grid.T
        rows = np.ravel_multi_index((a, 8 - b, c), flip.SHAPE)
        restored = np.ascontiguousarray(corrupt[..., rows])
        np.testing.assert_array_equal(restored, full)
        after = old.adjusted.score.evaluate(
            laws[e], restored, rates[:, None], actual, cost
        )
        np.testing.assert_array_equal(after, clean[t])
    return report_delta(clean, wrong, change), {
        "corrupt": wrong,
        "change": change,
        "extra": wrong - clean,
    }


def report():
    prev.verify(old.DEST, LOCK)
    prev.verify(old.old.DEST, old.LOCK)
    d = json.loads(old.DEST.read_text())
    assert d["source"] == old.LOCK and d["registration"] == REG
    doc = {
        k: d[k]
        for k in (
            "registration",
            "actual",
            "cost",
            "paths",
            "correlation",
            "archiveCost",
            "arms",
            "fields",
        )
    }
    doc.update(
        run=5660,
        source=LOCK,
        changes=CHANGED,
        axes={
            "corrupt": "environment noise arm field. NPZ prepends seed and inserts repeat after noise",
            "extra": "corrupt minus clean. Axes as corrupt",
            "change": "as corrupt with changes in place of field",
            "maxChange": "as change, maximum over seeds and repeats",
        },
    )
    raw = {}
    with np.load(old.old.RAW) as f, np.load(old.RAW) as g:
        np.testing.assert_array_equal(g["arms"], old.ARMS)
        for name in check.MODELS:
            doc[name], values = evaluate(f, g, name, doc["cost"])
            raw.update({name + "_" + k: v for k, v in values.items()})
    doc["restoredExactly"] = True
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "source",
            "actual",
            "arms",
            "fields",
            "changes",
            "correlation",
        ),
    )
