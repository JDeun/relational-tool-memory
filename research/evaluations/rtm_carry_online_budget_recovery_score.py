"""R4736-4752. Freeze the old 15-reader ensemble and replace only the gated read."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_recovery_fit as train
import torch

rule = train.rule
blend = rule.blend
src = rule.src
prior = src.previous
METHODS = (
    *blend.METHODS[:7],
    "R4700",
    "R4700Direct",
    "R4676",
    "ensemble",
    "ensembleMixed",
    "first",
    "fixed",
    "always",
)
SEEDS = tuple(range(475201, 475207))
CHECK = train.ROOT / "rtm-autoresearch-4721-recovery-check.json"


def inputs(check):
    assert src.sha(train.REF) == train.LOCK and src.sha(rule.REF) == rule.LOCK
    old = json.loads(train.REF.read_text())
    ref = json.loads(blend.REPORT.read_text())
    assert (
        ref["run"] == 4664
        and src.sha(blend.REPORT) == json.loads(rule.REF.read_text())["source"]
    )
    _, (_, table, _, cap, features, scores), hashes, files = src.inputs(False)
    assert hashes == ref["inputs"] and files == ref["weights"]
    ((batch, locks, fresh), tables, stamps), stats = train.checked()
    assert stats == json.loads(CHECK.read_text()) and hashes == stamps
    assert set(features) == set(fresh)
    for k in features:
        np.testing.assert_array_equal(features[k], fresh[k])
    if check:
        new = scores
        paths = {}
    else:
        with train.fitted():
            new, paths = src.readers(batch, tables, stamps, locks)
    return old, (features, table, cap, scores[:, :7], new[:, :7]), paths


def gains(panel, i, t, features, table, cap, old, new):
    n, p, q, _w, y, v, *_ = panel
    a = p[t]
    with np.load(blend.train.state.path(i + 5)) as z:
        steps, flips = z["steps"], z["flips"]
    u = steps[:, 5] + 2
    np.testing.assert_array_equal(v, steps[:, 6])
    ab, ba = prior.score.study.cross_predictions(i)[:, t]
    move, early, key = prior.fit.cells(a, q[t], ab, ba, u, v)
    loc = src.index(features, n, t, u, v)
    opened = rule.choose(features["x"])[loc]
    time = np.arange(64)
    late = (v > u)[:, None, None] & (time >= v[:, None, None])
    age = (time - np.where(late, v[:, None, None], u[:, None, None])).clip(0)
    m = np.minimum(
        table[2 * (age + 64 * late) + (move > 0)], np.where(early, cap[key], 1.0)
    )
    side = (move < 0).astype(int)

    def rate(s):
        val = s[:, loc, side]
        return m + val * np.where(val < 0, m, 1 - m)

    # Explicitly assemble predictions from the old ensemble on every path.
    e = np.zeros_like(a)
    em = np.zeros_like(a)
    for row in old:
        e += rate(row[[1, 6, 3]]).sum(0) / 15
        em += rate(row[[1, 6, 3, 2]]).sum(0) / 20
    result = np.zeros((len(METHODS), *a.shape))
    checks = []
    errs = []
    for row, orig in zip(new, old, strict=True):
        pred = rate(row[list(blend.SELECT)])
        np.testing.assert_array_equal(pred[1], m)
        changed = (3 * e + np.where(opened, pred, m)) / 4
        always = (3 * e + pred[0]) / 4
        baseline = rate(orig[:2])
        keep = (3 * e + np.where(opened, baseline, m)) / 4
        assert not np.where(opened, changed[0] - always, 0.0).any()
        assert not np.where(opened, 0.0, changed - changed[1]).any()
        r = np.concatenate(
            [
                changed,
                keep,
                np.stack(
                    [
                        (3 * e + baseline[0]) / 4,
                        e,
                        em,
                        np.zeros_like(e),
                        np.ones_like(e),
                        always,
                    ]
                ),
            ]
        )
        assert r.min() >= -1e-14 and r.max() <= 1 + 1e-14
        forecast = a + r * move
        assert np.max(abs(np.where(time < u[:, None, None], forecast - a, 0))) < 1e-14
        check = prior.fit.route.prior.trace.prefix.audit(
            np.moveaxis(forecast, 0, -1), steps, flips
        )
        assert check[0] > 0 and check[1] < 1e-10
        checks.append(check)
        delta = (y[:, None] - a) ** 2 - (y[:, None] - forecast) ** 2
        errs.append(
            float(abs(delta - (2 * (y[:, None] - a) - move * r) * move * r).max())
        )
        result += delta / 5
    assert max(errs) < 2e-15
    return result, [checks[0][0], max(v[1] for v in checks), max(errs)]


def report(check):
    old, args, files = inputs(check)

    def validate(tag, row):
        r = np.asarray(old["rows"][tag])
        diff = abs(
            row[[1, 7, 8, 9, 10, 11, 12, 13]] - r[[1, 0, 2, 9, 7, 8, 10, 11]]
        ).max()
        if check:
            diff = max(diff, abs(row[:7] - r[:7]).max(), abs(row[14] - r[9]))
        return float(diff)

    data = prior.paired.evaluate(
        METHODS, SEEDS, lambda panel, i, t: gains(panel, i, t, *args), validate
    )
    assert len(data["tests"]) == 168
    if check:
        print("R4700 old readers and ensemble", data["maxError"])
    else:
        print(
            json.dumps(
                {
                    "run": 4752,
                    "registration": train.REGISTER,
                    "source": train.LOCK,
                    "weights": files,
                    "check": src.sha(CHECK),
                    **data,
                },
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    report(p.parse_args().check)
