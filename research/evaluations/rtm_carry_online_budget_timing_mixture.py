"""R5346. Continuous mixtures before and after the next observation."""

import json

import numpy as np
import rtm_carry_online_budget_duration_trigger as trigger
import rtm_carry_online_budget_timing_limit as linear
import torch

REG = "54fb1be1975aa9238e96a7bd2d7cfead807687ac"
LOCK = "75bac4fd9e72c7571b84ea2490f75b1f88d1dc7b4b715e6fd689d3317513c2af"
direct, local, joint, prior, risk, f = (
    trigger.direct,
    trigger.local,
    trigger.joint,
    trigger.prior,
    trigger.risk,
    trigger.f,
)
TOL = linear.TOL
CORNERS = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])


def value(g, m, x):
    return g[:, 0] + (g[:, 1:3] - g[:, :1]) @ x + m @ (x * (1 - x))


def maximize(g, m):
    # Maximize one separable concave quadratic on [0,1]^2.
    slope = g[1:3] - g[0] + m
    z = np.divide(slope, 2 * m, out=(slope > 0).astype(float), where=m > 0)
    return np.clip(z, 0.0, 1.0)


def certify(g, m):
    if not (
        g.ndim == 2
        and len(g) > 0
        and g.shape[1] == 4
        and m.shape == (len(g), 2)
        and np.isfinite(g).all()
        and np.isfinite(m).all()
        and (m >= 0).all()
        and abs(g[:, 0] + g[:, 3] - g[:, 1] - g[:, 2]).max() <= TOL
    ):
        raise ValueError("Invalid timing game")
    cuts = []
    ids = []
    lower = -np.inf
    x = np.array([0.5, 0.5])
    for step in range(80):
        scores = value(g, m, x)
        i = int(scores.argmin())
        if scores[i] > lower:
            lower = float(scores[i])
            rates = x.copy()
        grad = g[i, 1:3] - g[i, 0] + m[i] * (1 - 2 * x)
        cuts.append(scores[i] + (CORNERS - x) @ grad)
        ids.append(i)
        lp = linear.certify(np.stack(cuts))
        w = np.bincount(ids, weights=lp["weights"], minlength=len(g))
        assert (w >= 0).all() and abs(w.sum() - 1) < 1e-12
        z = maximize(w @ g, w @ m)
        upper = float(w @ value(g, m, z))
        assert lower <= upper + TOL
        if upper - lower < 1e-13:
            return {
                "rates": rates.tolist(),
                "lower": lower,
                "upper": upper,
                "weights": w.tolist(),
                "steps": step + 1,
                "verdict": "positive"
                if lower > TOL
                else "negative"
                if upper < -TOL
                else "boundary",
            }
        x = np.asarray(lp["rates"])
    raise ArithmeticError("Uncertified quadratic optimum")


class Study(trigger.Study):
    def details(self, pred, first, target):
        previous = super().details(pred, first, target)
        u, a = pred[:, 14], pred[:, 19]
        early = pred[:, 20] - u
        late = pred[:, 0] - u
        assert not (early * late).any()
        np.testing.assert_allclose(u + early + late, a, atol=1e-14, rtol=0)
        blend = u + 0.25 * early + 0.75 * late
        base = (first - target) ** 2
        observed = base - (blend - target) ** 2
        oracle = base - np.minimum((u - target) ** 2, (a - target) ** 2)
        assert (oracle >= observed - TOL).all()
        extra = np.stack([early**2, late**2, observed, oracle], axis=1)
        return np.concatenate([previous, extra], axis=1)


def collect(study, windows, previous, baseline):
    rows = {}
    error = 0.0
    for key, block in study.blocks.items():
        w = np.asarray(windows[key])
        for a, b in (
            (block, previous["blocks"][key]),
            (w[..., :5], previous["gains"][key]),
        ):
            error = max(error, float(abs(a - np.asarray(b)).max()))
        for i, rate in enumerate(previous["rates"]):
            for j, arm in enumerate(previous["arms"]):
                for r, name in enumerate(previous["windows"]):
                    k = f"{arm}/{key}/{rate}/{name}"
                    v = w[r, i, j]
                    g = v[[2, 4, 0, 3]]
                    m = v[5:7]
                    expected = value(g[None], m[None], np.array([0.25, 0.75]))[0]
                    error = max(error, abs(float(expected - v[7])))
                    offset = g - np.asarray(baseline["rows"][k])
                    assert np.ptp(offset) < TOL and (r == 0 or abs(offset[0]) < TOL)
                    rows[k] = [*m.tolist(), float(v[8] - offset[0])]
    assert error < TOL and len(rows) == 96, error
    return rows, error


def solve(subset, baseline, rows):
    keys = subset["constraints"]
    g = np.array([baseline["rows"][k] for k in keys])
    extra = np.array([rows[k] for k in keys])
    cert = certify(g, extra[:, :2])
    assert cert["lower"] >= subset["lower"] - TOL
    assert cert["upper"] <= extra[:, 2].min() + TOL
    return {"constraints": keys, "oracle": float(extra[:, 2].min()), **cert}


@torch.no_grad()
def report(path=f.ROOT / "rtm-autoresearch-5345-timing-limit.json"):
    assert f.pred.sha(path) == LOCK
    baseline = json.loads(path.read_text())
    saved = f.ROOT / "rtm-autoresearch-5344-duration-trigger.json"
    assert f.pred.sha(saved) == baseline["source"] == linear.LOCK
    previous = json.loads(saved.read_text())
    old = direct.reference()
    ref = joint.prior_data()
    ceiling = f.ROOT / "rtm-autoresearch-5309-order-bound.json"
    assert f.pred.sha(ceiling) == local.split.CEILING
    gates = [prior.OrderTrust(np.array(s)) for s in ref["moments"]]
    src = risk.load(False)
    assert src[-1] == old["test"] == previous["test"]
    study = Study(trigger.internal.restore(old), gates, src, direct.evidence.ROOT)
    replay = prior.Study(gates, observer=study.reader)
    prior.partial.report(observer=replay, source=src)
    assert len(replay.seen) == 80 and study.reader.hashes == previous["hashes"]
    windows, error = joint.check(study, ref, json.loads(ceiling.read_text()))
    rows, err = collect(study, windows, previous, baseline)
    return {
        "run": 5346,
        "registration": REG,
        "source": LOCK,
        "diagnostic": True,
        "error": max(error, err),
        "fields": ["beforeSquared", "afterSquared", "oracleMargin"],
        "extra": rows,
        "global": {
            k: {name: solve(item, baseline, rows) for name, item in group.items()}
            for k, group in baseline["global"].items()
        },
        "groups": {
            k: solve(item, baseline, rows) for k, item in baseline["groups"].items()
        },
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
