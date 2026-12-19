"""R2859–2862. Activate the response write only for verified delivery errors."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_panel_score as prev
import torch

old, cohorts = prev.old, prev.cohorts
SEEDS, PHASES = prev.SEEDS, prev.PHASES
PRIMARY = CONTROLS = (
    "internal",
    "relationOff",
    "full",
    "none",
    "gatedDirect",
    "direct",
    "opposite",
)


def route(pred, wrong, active):
    enable = wrong[..., None] & active
    a = pred["internal"]
    b = pred["relationOff"]
    return {
        **pred,
        "gated": np.where(enable, a, b),
        "gatedDirect": np.where(enable, pred["direct"], b),
        "opposite": np.where(active & ~enable, a, b),
    }


def policy(n, pred):
    d, stops, x, j, _ = prev.read.panels.archive.inputs(n)
    h, p = np.indices((256, 9))
    out = []
    rates = []
    for t, stop in enumerate(stops):
        pos = h, p, stop
        wrong = ((d["flips"] >> j[pos]) & 1).astype(bool)
        np.testing.assert_array_equal(wrong, x[pos][..., 1, 3])
        active = np.arange(64) >= d["steps"][h, stop, None] + 2
        raw = dict(zip(prev.NAMES, pred[t], strict=True))
        v = route(raw, wrong, active)
        values = np.stack([v[k] for k in ("gated", *CONTROLS)])
        for a in values:
            np.testing.assert_array_equal(a[~active], d["base"][~active])
        count, err = prev.score.trial.prefix.audit(
            np.moveaxis(values, 0, -1), d["steps"], d["flips"]
        )
        assert count > 0 and err < 1e-10
        reached = d["steps"][:, -1, None] >= d["steps"][h, stop] + 2
        rates.append(
            [
                (wrong[sl] & reached[sl]).mean(0) @ old.W
                for sl in (slice(0, 128), slice(128, 256))
            ]
        )
        out.append(values)
    return np.stack(out), np.array(rates)


def analyze(num, den, loss, baseline):
    assert num.shape == (5, 2, 7, 6, 256) and den.shape == (5, 6, 256)
    rows, draws, profiles = {}, {}, {}
    for i, env in enumerate(("usual", "shifted")):
        s = slice(i * 128, (i + 1) * 128)
        rng = np.random.default_rng(SEEDS[i])
        n = num[..., s]
        d = den[..., s]
        a = np.zeros((cohorts.DRAWS, 2, len(PRIMARY), 2))
        b = np.zeros((cohorts.DRAWS, 2))
        for x, y in zip(n, d, strict=True):
            w = rng.multinomial(
                32, np.full(32, 1 / 32), size=(cohorts.DRAWS, 4)
            ).reshape(-1, 128)
            a += (w @ x[:, : len(PRIMARY), :2].reshape(-1, 128).T).reshape(
                -1, 2, len(PRIMARY), 2
            )
            b += w @ y[:2].T
        assert b.min() > 0 and d.sum((0, 2)).min() > 0
        boot = a / b[:, None, None, :]
        means = n.sum((0, 4)) / d.sum((0, 2))
        for t, name in enumerate(cohorts.SCHEDULES):
            q = loss[:, t, :, s].mean((0, 2))
            np.testing.assert_allclose(q[1:] - q[0], means[t, :, 0], rtol=0, atol=1e-13)
            for r, phase in enumerate(PHASES[:2]):
                ctrl = baseline["rows"][f"{name}/{phase}/{env}"]
                direct = n[:, t, 3, r] - n[:, t, 2, r]
                np.testing.assert_allclose(
                    direct.sum(-1) / d[:, r].sum(-1),
                    ctrl["byTrial"],
                    rtol=0,
                    atol=1e-13,
                )
            profiles[f"{env}/{name}"] = {
                "brier": dict(zip(("gated", *CONTROLS), q.tolist(), strict=True)),
                "counts": d.sum((0, 2)).tolist(),
                "gains": {
                    k: dict(zip(PHASES, z.tolist(), strict=True))
                    for k, z in zip(CONTROLS, means[t], strict=True)
                },
            }
            for j, k in enumerate(PRIMARY):
                for r, phase in enumerate(PHASES[:2]):
                    key = f"{env}/{name}/{k}/{phase}"
                    rows[key] = {
                        "mean": float(means[t, j, r]),
                        "byTrial": (n[:, t, j, r].sum(-1) / d[:, r].sum(-1)).tolist(),
                    }
                    draws[key] = boot[:, t, j, r]
    assert len(rows) == 56
    spreads = {k: x.std(ddof=1) for k, x in draws.items()}
    assert min(spreads.values()) > 0
    maximum = np.maximum.reduce(
        [abs(x - rows[k]["mean"]) / spreads[k] for k, x in draws.items()]
    )
    c = float(np.quantile(maximum, 0.95))
    for k, r in rows.items():
        r["interval"] = [float(r["mean"] + v * c * spreads[k]) for v in (-1, 1)]
    return {"critical": c, "rows": rows, "profiles": profiles}


def verify(result, source):
    for env in ("usual", "shifted"):
        for name in cohorts.SCHEDULES:
            for phase in PHASES[:2]:

                def part(k, g, scope=f"{env}/{name}", r=phase):
                    return source["rows"][f"{scope}/{k}/{r}/{g}"]["contribution"]

                c = part("relationOff", "correct")
                w = part("relationOff", "wrong")
                direct = part("direct", "wrong")
                checks = {
                    "internal": -c,
                    "relationOff": w,
                    "opposite": w - c,
                    "gatedDirect": direct,
                    "direct": direct + part("direct", "correct") - c,
                }
                for k, v in checks.items():
                    assert (
                        abs(result["rows"][f"{env}/{name}/{k}/{phase}"]["mean"] - v)
                        < 1e-13
                    )


def report(lock):
    influence = prev.fit.prior.study.policy.reference("2858-influence", lock)
    ref = prev.fit.prior.study.policy.reference(
        "2853-response-panel", influence["source"]
    )
    path = cohorts.ROOT / "rtm-autoresearch-2769-verification.json"
    assert prev.fit.model.sha(path) == old.BASELINE
    base = json.loads(path.read_text())
    methods, scalar, idx, keys = prev.material(ref["source"])
    assert keys == ref["panels"]
    ids = set()
    totals = []
    rates = []
    for i, n in enumerate(prev.read.panels.TRIALS):
        pred, _ = prev.forecasts(n, methods, scalar, idx[i])
        v, a = policy(n, pred)
        rates.append(a)
        totals.append(old.risks(n, v, ids, base["hashes"][i]))
        print(n, len(ids), file=sys.stderr, flush=True)
    assert len(ids) == 81920
    result = analyze(*(np.stack(z) for z in zip(*totals, strict=True)), base)
    verify(result, influence)
    avg = np.mean(rates, axis=0)
    for i, env in enumerate(("usual", "shifted")):
        for t, name in enumerate(cohorts.SCHEDULES):
            result["profiles"][f"{env}/{name}"]["readFraction"] = float(avg[t, i])
    return {
        "run": 2862,
        "source": lock,
        "ids": len(ids),
        "seeds": SEEDS,
        "draws": cohorts.DRAWS,
        **result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
