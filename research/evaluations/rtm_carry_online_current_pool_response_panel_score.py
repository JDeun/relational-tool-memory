"""R2849–2853. Five-panel exploratory comparisons of frozen response writes."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_panel_read as read
import rtm_carry_online_current_verification_score as old
import torch

fit = read.fit
cohorts = old.cohorts
score = fit.prior.score
PHASES = old.PHASES
SEEDS = old.SEEDS
PRIMARY = ("relationOff", "direct", "full", "none", "reversed", "external")
CONTROLS = (*PRIMARY, "scalar", "mixed", "mlp6", "mlp64")
NAMES = ("internal", *CONTROLS)


def material(lock):
    assert fit.model.sha(read.PATH) == lock
    read.locked.study.verify(read.locked.LOCK)
    source = fit.train.old.score.test
    with np.load(source.PATHS["0.8B"]) as f:
        kernel, scale = f["mixed"], float(f["scale"])
    keys = [fit.model.sha(p) for p in read.panels.PATHS.values()]
    u, idx = read.unique()
    with np.load(read.PATH) as d, np.load(fit.PATH) as w:
        assert tuple(d["names"]) == fit.READ and str(d["weights"]) == read.locked.LOCK
        np.testing.assert_array_equal(d["sources"], keys)
        np.testing.assert_array_equal(d["inputs"], u)
        np.testing.assert_array_equal(d["index"], idx)
        np.testing.assert_array_equal(d["ordinary"], [6, 0])
        assert (
            abs(d["checks"]).max() < 1e-8
            and d["checks"].shape == (6,)
            and (d["seconds"] > 0).all()
        )
        s = d["scores"]
        assert s.shape == (len(fit.READ), len(u), 4) and np.isfinite(s).all()
        assert not s[-2].any()
        zero = u[:, 1, 4] == 0
        np.testing.assert_allclose(s[0, zero], s[-1, zero], atol=1e-10, rtol=0)
        methods = {}
        for k, y in zip(fit.READ, s, strict=True):
            if k in fit.FIT and k != "internal":
                np.testing.assert_allclose(
                    y,
                    fit.prior.study.prev.reconstruct(u, k, w[k], kernel, scale),
                    atol=1e-10,
                    rtol=0,
                )
            key = k if k in fit.FIT else "internal"
            methods[k] = (np.tanh(y), w[key + "_theta"])
        return methods, w["scalar_theta"], idx, keys


def forecasts(n, methods, scalar, index):
    d, stops, pair, live, combined, stats = read.load(n)
    b = d["base"]
    x = pair[..., 0, :, :]
    common = fit.fixed().numpy()
    signals = {"scalar": (x[..., 1, 4:5], scalar)}
    for k, (y, t) in methods.items():
        vals = y[index]
        signals[k] = (vals[..., 0, :] - vals[..., 1, :], t)
    h, p = np.indices((256, 9))
    j = read.panels.archive.inputs(n)[3]
    out = []
    errors = []
    for stop in stops:
        pos = h, p, stop
        chosen = j[pos]
        wrong = (d["flips"] >> chosen) & 1
        np.testing.assert_array_equal(wrong, x[pos][..., 1, 3])
        columns, f, active = fit.train.features(
            b, d["verified"][h, p, chosen], d["steps"][h, stop], stop, wrong
        )
        _, design, _ = fit.base.prior.features(columns, b, f, stats[pos], combined[pos])
        valid = live[pos]
        assert (valid <= active).all()
        pred = {"none": b, "full": f}
        gates = []
        for k, (s, t) in signals.items():
            gate = fit.gate(
                *(torch.from_numpy(q) for q in (design, common, s[pos], t, valid))
            ).numpy()
            if k == "relationOff":
                np.testing.assert_allclose(
                    gate,
                    fit.prior.study.choice(design[..., 15], design @ common),
                    atol=1e-12,
                    rtol=0,
                )
            gates.append(gate)
            pred[k] = fit.prior.prediction(gate, b, f)
        pred["external"] = np.mean(
            [pred[k] for k in ("direct", "mixed", "mlp6", "mlp64", "scalar")], 0
        )
        np.testing.assert_array_equal(
            pred["internal"][~valid], pred["relationOff"][~valid]
        )
        values = np.stack([pred[k] for k in NAMES])
        assert (
            np.isfinite(values).all()
            and values.min() >= -1e-12
            and values.max() <= 1 + 1e-12
        )
        np.testing.assert_allclose(
            values[:, ~active],
            np.broadcast_to(b[~active], values[:, ~active].shape),
            atol=1e-13,
            rtol=0,
        )
        count, err = score.trial.prefix.audit(
            np.stack([*pred.values(), *gates, valid], -1), d["steps"], d["flips"]
        )
        assert count > 0 and err < 1e-10
        errors.append([count, err])
        out.append(values)
    return np.stack(out), errors


def analyze(num, den, loss, baseline):
    assert num.shape == (5, 2, 10, 6, 256) and den.shape == (5, 6, 256)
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
                "brier": dict(zip(("internal", *CONTROLS), q.tolist(), strict=True)),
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
    assert len(rows) == 48
    spreads = {k: x.std(ddof=1) for k, x in draws.items()}
    assert min(spreads.values()) > 0
    maximum = np.maximum.reduce(
        [abs(x - rows[k]["mean"]) / spreads[k] for k, x in draws.items()]
    )
    c = float(np.quantile(maximum, 0.95))
    for k, r in rows.items():
        r["interval"] = [float(r["mean"] + v * c * spreads[k]) for v in (-1, 1)]
    return {"critical": c, "rows": rows, "profiles": profiles}


def report(lock):
    path = cohorts.ROOT / "rtm-autoresearch-2769-verification.json"
    assert fit.model.sha(path) == old.BASELINE
    baseline = json.loads(path.read_text())
    assert baseline["order"] == list(read.panels.TRIALS)
    methods, scalar, idx, hashes = material(lock)
    totals = []
    errors = {}
    ids = set()
    for i, n in enumerate(read.panels.TRIALS):
        pred, errors[str(n)] = forecasts(n, methods, scalar, idx[i])
        totals.append(old.risks(n, pred, ids, baseline["hashes"][i]))
        print(n, len(ids), file=sys.stderr, flush=True)
    assert len(ids) == 81920
    result = analyze(*(np.stack(z) for z in zip(*totals, strict=True)), baseline)
    return {
        "run": 2853,
        "source": lock,
        "panels": hashes,
        "training": read.locked.LOCK,
        "base": old.BASELINE,
        "ids": len(ids),
        "errors": errors,
        "draws": cohorts.DRAWS,
        "seeds": SEEDS,
        **result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
