"""R4768. Test withdrawal using the signed read before any outcome scoring."""

import json

import numpy as np
import rtm_carry_online_budget_recovery_score as old
import torch

REGISTER = "db98de62a4fe74935eeabee3911f01bbeef8da3e"
METHODS = (
    *old.METHODS[:7],
    "opposite",
    "firstState",
    "requestState",
    "R4700",
    "R4700Direct",
    "first",
    "fixed",
)
SEEDS = tuple(range(476801, 476807))
prior = old.prior
src = old.src
blend = old.blend


def report():
    assert src.sha(old.train.REF) == old.train.LOCK
    ref = json.loads(old.train.REF.read_text())
    trained = json.loads(blend.REPORT.read_text())
    assert ref["source"] == src.sha(old.rule.REF)
    assert json.loads(old.rule.REF.read_text())["source"] == src.sha(blend.REPORT)
    _, (_, table, _, cap, features, scores), hashes, files = src.inputs(False)
    assert hashes == trained["inputs"] and files == trained["weights"]
    assert scores.shape[:2] == (5, 11)
    _, coeff, _ = blend.coefficients(scores[:, :7])
    mass = {}

    def compute(panel, i, t):
        n, p, q, w, y, v, *_ = panel
        a = p[t]
        with np.load(blend.train.state.path(i + 5)) as z:
            steps, flips = z["steps"], z["flips"]
        u = steps[:, 5] + 2
        np.testing.assert_array_equal(v, steps[:, 6])
        ab, ba = prior.score.study.cross_predictions(i)[:, t]
        d, early, key = prior.fit.cells(a, q[t], ab, ba, u, v)
        loc = src.index(features, n, t, u, v)
        side = (d < 0).astype(int)
        when = np.arange(64)
        late = (v > u)[:, None, None] & (when >= v[:, None, None])
        age = (when - np.where(late, v[:, None, None], u[:, None, None])).clip(0)
        m = np.minimum(
            table[2 * (age + 64 * late) + (d > 0)], np.where(early, cap[key], 1.0)
        )
        x = coeff[loc, side]
        e = m * (1 + x[..., 0]) + (1 - m) * x[..., 1]
        opened = old.rule.choose(features["x"])[loc]
        possible = (abs(e * d) > 1e-12) * w[t, ..., None]
        count = np.zeros(10)
        total = np.zeros((len(METHODS), *a.shape))
        checks = []
        for row in scores:
            raw = row[[*blend.SELECT, 0, 7, 9]][:, loc, side]
            raw[7] *= -1
            veto = raw < -1e-12
            assert not veto[1].any()
            count += (possible * veto).sum((1, 2, 3)) / 5
            z = np.where(opened, raw[[0, 2]], 0)
            base = (3 * e + m + np.where(z < 0, m, 1 - m) * z) / 4
            rate = np.concatenate(
                (
                    np.where(veto, 0, e),
                    base,
                    np.zeros_like(a[None]),
                    np.ones_like(a[None]),
                )
            )
            assert rate.min() >= -1e-14 and rate.max() <= 1 + 1e-14
            pred = a + d * rate
            assert np.max(abs(np.where(when < u[:, None, None], pred - a, 0))) < 1e-14
            size, error = prior.fit.route.prior.trace.prefix.audit(
                np.moveaxis(pred, 0, -1), steps, flips
            )
            assert size > 0 and error < 1e-10
            delta = (y[:, None] - a) ** 2 - (y[:, None] - pred) ** 2
            diff = float(
                abs(delta - (2 * (y[:, None] - a) - rate * d) * rate * d).max()
            )
            assert diff < 2e-15
            np.testing.assert_array_equal(delta[:10], np.where(veto, 0, delta[1]))
            total += delta / 5
            checks.append([size, error, diff])
        mass[f"{n}/{prior.score.factor.seal.SCHEDULES[t]}"] = {
            "eligible": float(possible.sum()),
            "withdrawn": count.tolist(),
        }
        return total, np.max(checks, axis=0).tolist()

    def validate(key, row):
        baseline = np.array(ref["rows"][key])
        return float(abs(row[[1, 10, 11, 12, 13]] - baseline[[7, 0, 2, 10, 11]]).max())

    data = prior.paired.evaluate(METHODS, SEEDS, compute, validate)
    assert len(data["tests"]) == 156
    return {
        "registration": REGISTER,
        "run": 4768,
        "source": old.train.LOCK,
        "mass": mass,
        **data,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
