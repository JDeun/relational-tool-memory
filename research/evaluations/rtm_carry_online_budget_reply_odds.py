"""R4817–4832. Scale the second update by the odds against its realized reply."""

import json

import numpy as np
import rtm_carry_online_budget_recovery_score as previous
import rtm_carry_online_budget_reply_value as reply
import torch

REGISTER = "60b89c00bc3892ed8eb5cc1ce892dfb8895267cb"
VALUE = reply.ROOT / "rtm-autoresearch-4816-reply-value.json"
METHODS = (
    *previous.src.METHODS[:7],
    "scaledE",
    "scaledF",
    "scaledB",
    "first",
    "R4664",
    "R4664Direct",
    "ensemble",
    "fixed",
    "both",
    "R4700",
    "R4700Direct",
    "opposite",
    "binary",
    "current",
)
SEEDS = tuple(range(483201, 483207))
src = previous.src
prior = previous.prior
blend = previous.blend


def odds(p):
    assert p.min() > 0 and p.max() < 1
    return np.minimum((1 - p) / p, 1.0)


def scaling(p, flips, u, v):
    time = np.arange(64)
    live = time >= u[:, None, None]
    late = (v > u)[:, None, None] & (time >= v[:, None, None])
    now = np.where(live, np.where(((flips >> 5) & 1)[..., None], p, 1 - p), 0.5)
    clock = np.where(late, v[:, None, None], u[:, None, None])
    held = np.take_along_axis(now, clock, axis=-1)
    scale = odds(held)
    np.testing.assert_array_equal(
        np.where(time == clock, scale, 0.0), np.where(time == clock, odds(now), 0.0)
    )
    assert not (live & (clock > time)).any()
    np.testing.assert_allclose(
        scale * held, np.minimum(held, 1 - held), atol=1e-15, rtol=0
    )
    return scale, odds(1 - held), held < 0.5, odds(now)


def report():
    assert src.sha(previous.train.REF) == previous.train.LOCK
    registered = json.loads(previous.train.REF.read_text())
    base = json.loads(blend.REPORT.read_text())
    assert src.sha(previous.rule.REF) == registered["source"]
    assert src.sha(blend.REPORT) == json.loads(previous.rule.REF.read_text())["source"]
    values = json.loads(VALUE.read_text())
    assert values["registration"] == reply.REGISTER and values["run"] == 4816
    _, (_, table, _, cap, features, scores), hashes, files = src.inputs(False)
    assert base["inputs"] == hashes and base["weights"] == files
    _, coeff, _ = blend.coefficients(scores[:, :7])
    shares = {}

    def compute(panel, i, t):
        n, p, q, w, y, v, *_ = panel
        a = p[t]
        data = reply.path(i)
        assert src.sha(data) == values["inputs"][str(n)]["sha"]
        with np.load(blend.train.state.path(i + 5)) as z, np.load(data) as f:
            steps, flips = z["steps"], z["flips"]
            assert int(f["trial"]) == n and str(f["state"]) == hashes[i + 5]
            prob = f["values"][0, t]
        u = steps[:, 5] + 2
        np.testing.assert_array_equal(v, steps[:, 6])
        lam, opposite, binary, current = scaling(prob, flips, u, v)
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
        opened = previous.rule.choose(features["x"])[loc]
        eligible = (abs(d) > 1e-12) * w[t, ..., None]
        shares[f"{n}/{prior.score.factor.seal.SCHEDULES[t]}"] = [
            float((eligible * s).sum()) for s in (1, lam, binary, current)
        ]
        out = np.zeros((len(METHODS), *a.shape))
        checks = []
        for row in scores:
            raw = row[:7, loc, side]
            z = m + np.where(raw < 0, m, 1 - m) * raw
            np.testing.assert_array_equal(z[5], m)
            prior_move = d * (0.75 * e + 0.25 * np.where(opened, z[:2], m))
            full = q[t] - a
            updates = np.concatenate([d * z, d[None] * e, d[None], full[None]])
            move = np.concatenate(
                [
                    lam * updates,
                    np.zeros_like(a[None]),
                    updates[[0, 1, 7, 8, 9]],
                    prior_move,
                    np.stack([opposite, binary, current]) * updates[0],
                ]
            )
            pred = a + move
            assert pred.min() > -1e-12 and pred.max() < 1 + 1e-12
            assert np.max(abs(np.where(when < u[:, None, None], move, 0))) < 1e-13
            size, err = prior.fit.route.prior.trace.prefix.audit(
                np.moveaxis(pred, 0, -1), steps, flips
            )
            assert size > 0 and err < 1e-10
            delta = (y[:, None] - a) ** 2 - (y[:, None] - pred) ** 2
            difference = float(abs(delta - (2 * (y[:, None] - a) - move) * move).max())
            assert difference < 2e-15
            out += delta / 5
            checks.append([size, err, difference])
        return out, np.max(checks, axis=0).tolist()

    def validate(k, row):
        ref = np.array(registered["rows"][k])
        old = np.array(base["rows"][k])
        return float(
            max(
                abs(row[[10, 11, 12, 14]] - old[[7, 0, 1, 8]]).max(),
                abs(row[[13, 16, 17]] - ref[[7, 0, 2]]).max(),
                abs(row[15] - values["rows"][k][3]),
            )
        )

    result = prior.paired.evaluate(METHODS, SEEDS, compute, validate)
    assert len(result["tests"]) == 240
    return {
        "run": 4832,
        "registration": REGISTER,
        "source": previous.train.LOCK,
        "value": src.sha(VALUE),
        "mass": shares,
        **result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
