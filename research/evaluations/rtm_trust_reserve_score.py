"""R1307. Compare 7+1 checks with eight rechecks on the same 64 pairs."""

import argparse

import numpy as np
import rtm_trust_predictive as extra
import rtm_trust_reserve as study
import rtm_trust_windows_score as old
import torch

b, plan = study.b, study.plan
EXTRA = "27882138b391b142ddbb804ca332f4eecf4e9bd6e1bd81cd540b46976f4231b9"


def scores(key):
    raw = b.fresh.read(study.PATH)
    doc = b.fresh.read(plan.PATH)
    alt = b.fresh.read(extra.PATH)
    nine = b.fresh.read(study.win.PATH)
    assert study.digest(raw) == key and study.digest(nine) == old.LOCK
    assert (
        study.digest(alt) == EXTRA
        and study.digest(doc) == raw["source"] == alt["source"] == extra.prev.LOCK
    )
    assert nine["observations"] == raw["observations"] == study.win.LOCK
    _, y, phase = plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    active = np.isin(phase, [1, 2])
    rows = raw["entries"]
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        study.verify(left, right)
    losses = {}

    def measure(z):
        return old.measures(np.asarray(z), y, phase)

    for data, names in ((doc, plan.policy.POLICIES), (alt, extra.NAMES)):
        for k in names:
            if k != "all":
                losses[k] = measure([v[k]["joint"] for v in data["paths"]])
    seven = measure([r["prior"] for r in rows])
    post = old.measures(
        np.array([v["post"] for v in rows]), y[:, None, :], phase[:, None, :]
    )
    masks = np.array([r["masks"] for r in rows])
    assert masks.shape == (128, 4, 8, 64)
    indices = np.arange(128)
    picks = {k: np.array([r["pick"][k] for r in rows]) for k in rows[0]["pick"]}
    costs = {}
    for i, mode in enumerate(("persist", "current", "until", "differentRoutine")):
        data = tuple(
            np.where(masks[:, i], z, p[:, None, :])
            for z, p in zip(post, seven, strict=True)
        )
        for name, idx in picks.items():
            if i and name != "conflict":
                continue
            costs[name + "_" + mode] = tuple(z[indices, idx] for z in data)
        if i == 0:
            costs["uniform_persist"] = tuple(z.mean(1) for z in data)
    assert not costs.keys() & losses.keys()
    primary = "conflict_persist"
    eight = losses["active"]
    all_rows = losses | costs
    gains = np.stack([eight[0] - v[0] for v in all_rows.values()])
    j = list(all_rows).index(primary)
    comparisons = next(v for i, v in enumerate(old.compare_all(gains)) if i == j)
    vs = {k: val for k, val in zip(all_rows, comparisons, strict=True) if k != primary}
    report = {}
    for k, (tool, cause) in (all_rows | {"seven": seven}).items():
        gain = eight[0] - tool
        report[k] = {
            "brier": float(tool.mean()),
            "causeBrier": float(cause[active].mean()),
            "phases": [float(gain[phase == i].mean()) for i in range(5)],
            "causeGain": float((eight[1] - cause)[active].mean()),
        }
    main = report[primary]
    ok = min(main["causeGain"], *main["phases"][2:]) >= 0

    def compare(x):
        return study.choice.old.study.compare(x, True)

    selected = np.array(
        [v["post"][i] for v, i in zip(nine["entries"], picks["conflict"], strict=True)]
    )
    nine_loss = measure(selected)[0]
    value = seven[0] - costs[primary][0]
    expense = seven[0] - eight[0]
    np.testing.assert_allclose(value - expense, gains[j], rtol=0, atol=1e-12)
    steps = np.array([r["steps"] for r in rows])
    now = np.arange(64)[None, :]
    limit = steps[:, 7, None]
    assert np.max(abs(expense[now < limit])) < 1e-10
    np.testing.assert_allclose(
        nine_loss[now < limit], costs[primary][0][now < limit], rtol=0, atol=1e-10
    )
    return {
        "run": 1307,
        "source": key,
        "primary": primary,
        "newTargets": 0,
        "pairs": 64,
        "arms": report,
        "vs": vs,
        "protected": ok,
        "pass": ok and all(v["pass"] for v in vs.values()),
        "selected": np.bincount(picks["conflict"], minlength=8).tolist(),
        "confirmationGain": compare(value),
        "foregoneRecheck": compare(expense),
        "ninthGain": compare(costs[primary][0] - nine_loss),
        "nineVsEight": compare(eight[0] - nine_loss),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    b.decoder.print_report(scores(parser.parse_args().predictions))
