"""R4801–4812. Does information supplied by the second verification help?"""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_evidence_fit as fit
import rtm_carry_online_budget_recovery_score as ref
import torch

src = ref.src
prior = ref.prior
blend = ref.blend
METHODS = (
    *src.METHODS[:9],
    "R4664",
    "R4664Direct",
    "zero",
    "zeroDirect",
    "reverse",
    "reverseDirect",
    "ensemble",
    "R4700",
    "R4700Direct",
    "newEnsemble",
)
SEEDS = tuple(range(481201, 481207))
CHECK = fit.ROOT / "rtm-autoresearch-4786-evidence-check.json"


def inputs(check):
    assert src.sha(fit.REF) == fit.LOCK and src.sha(ref.train.REF) == ref.train.LOCK
    old = json.loads(fit.REF.read_text())
    gate = json.loads(ref.train.REF.read_text())
    _, (_, table, _, cap, features, scores), hashes, files = src.inputs(False)
    assert hashes == old["inputs"] and files == old["weights"]
    ((batch, locks, fresh), tables, stamps), stats = fit.checked()
    assert (
        hashes == stamps
        and stats == json.loads(CHECK.read_text())
        and set(fresh) == set(features)
    )
    for key in features:
        if key != "x":
            np.testing.assert_array_equal(features[key], fresh[key])
    if check:
        signal = scores
        paths = {}
    else:
        with fit.fitted():
            signal, paths = src.readers(batch, tables, hashes, locks)
    return old, gate, paths, (features, table, scores, cap, fresh, signal)


def extra(panel, i, t, features, table, scores, cap, fresh, signal):
    n, p, q, _w, y, v, *_ = panel
    a = p[t]
    with np.load(fit.train.state.path(i + 5)) as z:
        steps, flips = z["steps"], z["flips"]
    u = steps[:, 5] + 2
    ab, ba = prior.score.study.cross_predictions(i)[:, t]
    move, early, key = prior.fit.cells(a, q[t], ab, ba, u, v)
    loc = src.index(features, n, t, u, v)
    np.testing.assert_array_equal(loc, src.index(fresh, n, t, u, v))
    opened = ref.rule.choose(features["x"])[loc]
    time = np.arange(64)
    late = (v > u)[:, None, None] & (time >= v[:, None, None])
    age = (time - np.where(late, v[:, None, None], u[:, None, None])).clip(0)
    m = np.minimum(
        table[2 * (age + 64 * late) + (move > 0)], np.where(early, cap[key], 1.0)
    )
    side = (move < 0).astype(int)

    def rate(z):
        return m + np.where(z < 0, m, 1 - m) * z

    def ensemble(arr):
        # Mix forecasts first. Compare to a separate expansion via signed coefficients.
        out = sum(rate(row[[1, 6, 3]][:, loc, side]).sum(0) for row in arr) / 15
        _, e, _ = blend.coefficients(arr[:, :7])
        x = e[loc, side]
        np.testing.assert_allclose(
            out, m * (1 + x[..., 0]) + (1 - m) * x[..., 1], atol=2e-15, rtol=0
        )
        return out

    e = ensemble(scores)
    new = ensemble(signal)
    total = np.zeros((4, *a.shape))
    audit = []
    for row in scores:
        raw = np.where(opened, row[:2, loc, side], 0.0)
        pred = a + move * np.stack([e, *(0.75 * e + 0.25 * rate(raw)), new])
        assert np.max(abs(np.where(time < u[:, None, None], pred - a, 0))) < 1e-14
        count, diff = prior.fit.route.prior.trace.prefix.audit(
            np.moveaxis(pred, 0, -1), steps, flips
        )
        assert count > 0 and diff < 1e-10
        audit.append(diff)
        total += ((y[:, None] - a) ** 2 - (y[:, None] - pred) ** 2) / 5
    return total, max(audit)


def report(check):
    old, gate, files, args = inputs(check)
    activity = {}

    def compute(panel, i, t):
        g, stamp = src.gains(panel, i, t, *args, activity)
        ext, diff = extra(panel, i, t, *args)
        stamp[1] = max(stamp[1], diff)
        return np.concatenate([g, ext]), stamp

    def validate(key, row):
        a = np.array(old["rows"][key])
        b = np.array(gate["rows"][key])
        errs = [
            abs(row[[5, 7, 8, 9, 10]] - a[[5, 7, 8, 0, 1]]).max(),
            abs(row[[15, 16, 17]] - b[[7, 0, 2]]).max(),
        ]
        if check:
            errs.extend(
                (
                    abs(row[:9] - a[:9]).max(),
                    abs(row[11:15] - a[11:15]).max(),
                    abs(row[15] - row[18]),
                )
            )
        return float(max(errs))

    result = prior.paired.evaluate(METHODS, SEEDS, compute, validate)
    assert len(result["tests"]) == 216 and len(activity) == 12
    for tag, details in activity.items():
        row = result["rows"][tag + "/all"]
        for k, method in enumerate(("internal", "direct")):
            assert abs(row[k] - row[11 + k] - details[method]["total"]) < 1e-15
    if check:
        print("R4664 and R4700 replay", result["maxError"])
        return
    print(
        json.dumps(
            {
                "run": 4812,
                "registration": fit.REGISTER,
                "source": fit.LOCK,
                "gate": ref.train.LOCK,
                "check": src.sha(CHECK),
                "weights": files,
                "changed": activity,
                **result,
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
