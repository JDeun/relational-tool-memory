"""R2776–2779. Replay R2760 on five previously scored panels. Exploratory only."""

import json
import sys

import numpy as np
import rtm_carry_online_current_verification_read as read
import torch

data = read.data
cohorts = data.cohorts
fit = read.fit
score = read.scoring
W = cohorts.boundary.W
PRIMARY = ("relationOff", "direct", "full", "none")
CONTROLS = (
    *PRIMARY,
    "plainInternal",
    "plainDirect",
    "mixed",
    "mlp6",
    "mlp64",
    "sameOnly",
)
PHASES = ("all", "matchedReturn", "change", "fault", "returnedFault", "novel")
SEEDS = (277901, 277902)
BASELINE = "8107cfbd809656ceb02414cf50bb8dc4e76c17d65086244268c45a96138efbc8"


def material(lock):
    assert data.model.sha(read.PATH) == lock
    score.verify(read.LOCK)
    u, index, keys = read.features()
    with np.load(read.PATH) as f, np.load(fit.PATH) as w:
        assert str(f["weights"]) == read.LOCK and tuple(f["names"]) == fit.READ
        np.testing.assert_array_equal(f["sources"], keys)
        np.testing.assert_array_equal(f["index"], index)
        np.testing.assert_array_equal(f["inputs"], u)
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert abs(f["checks"]).max() < 1e-8 and (f["seconds"] > 0).all()
        raw, refs = f["scores"], f["ref_scores"]
        assert raw.shape == (len(fit.READ), len(u), 4) and np.isfinite(raw).all()
        np.testing.assert_allclose(refs, w["ref_scores"], rtol=0, atol=1e-10)
        assert not raw[-1].any() and not refs[-1].any()
        with np.load(score.policy.old.score.test.PATHS["0.8B"]) as r:
            kernel, scale = r["mixed"], float(r["scale"])
        methods = {}
        for k, v, a in zip(fit.READ, raw, refs, strict=True):
            name = "internal" if k == "relationOff" else k
            kind = fit.PLAIN.get(name, name)
            if kind != "internal":
                np.testing.assert_allclose(
                    v,
                    score.reconstruct(u, kind, w[name], kernel, scale),
                    atol=1e-10,
                    rtol=0,
                )
            methods[k] = (np.tanh(v), np.tanh(a), w[name + "_theta"])
    return methods, index, keys


def forecasts(n, raw, idx, key):
    d, stops, x, j, hsh = data.inputs(n)
    assert hsh == key
    stats = data.verify(n, d, j, key)
    h, p = np.indices((256, 9))
    methods = {}
    bit = x[..., 1, 3].astype(int)
    for k, (scores, refs, t) in raw.items():
        z = scores[idx] - refs[bit, np.arange(4)]
        methods[k] = (z, t)
    rank = score.policy.train.data.rank
    rank.audit(np.stack([v[0] for v in methods.values()], -1)[:, :, rank.T], d["flips"])
    out = []
    errors = []
    for stop in stops:
        pos = h, p, stop
        chosen = j[pos]
        wrong = (d["flips"] >> chosen) & 1
        np.testing.assert_array_equal(wrong, bit[pos])
        columns, f, active = fit.base.train.features(
            d["base"], d["verified"][h, p, chosen], d["steps"][h, stop], stop, wrong
        )
        design = fit.joint.traces.features(columns, f - d["base"], True)
        q = stats[pos]
        assert not q[~active].any()
        pair = fit.base.inputs(d["base"], f, q)
        pred = fit.base.reg.split(d["base"], f, q)
        for k, (z, t) in methods.items():
            forecast, a = score.estimate(z[pos], t, design, pair)
            if k == "relationOff":
                check = fit.base.strength(
                    torch.from_numpy(z[pos]), fit.common(), torch.from_numpy(design)
                )
                np.testing.assert_allclose(a, check.numpy(), atol=1e-12, rtol=0)
            pred[k] = np.where(active, forecast, d["base"])
            count, err = score.score.trial.prefix.audit(
                np.where(active[..., None], a, 0), d["steps"], d["flips"]
            )
            assert count > 0 and err < 1e-10
            errors.append(err)
        values = np.stack([pred[k] for k in ("internal", *CONTROLS)])
        assert (
            np.isfinite(values).all()
            and values.min() >= -1e-12
            and values.max() <= 1 + 1e-12
        )
        np.testing.assert_array_equal(
            values[:, ~active],
            np.broadcast_to(d["base"][~active], (len(values), (~active).sum())),
        )
        count, err = score.score.trial.prefix.audit(
            np.moveaxis(values, 0, -1), d["steps"], d["flips"]
        )
        assert count > 0 and err < 1e-10
        errors.append(err)
        out.append(values)
    return np.stack(out), float(max(errors))


def risks(n, pred, ids, hash_value):
    m = data.TRIALS[n]
    path = cohorts.ROOT / f"rtm-autoresearch-{n}-{m.__name__.split('_')[-2]}.json"
    assert m.seal.sha(path) == hash_value
    summary = json.loads(path.read_text())
    entries = m.panel.b.fresh.read(m.panel.PATH)["entries"]
    labels = []
    for e in entries:
        attempts = m.panel.prior.panel.attempts(e)
        assert len(set(attempts)) == len(attempts) == 2048 and ids.isdisjoint(attempts)
        ids.update(attempts)
        v = e["version"]
        target = m.seal.target(v)
        assert m.seal.sha(target) == summary["sources"][str(v)]["sha256"]
        labels.append(m.decode(e, m.panel.b.fresh.read(target), summary["seal"]))
    y, phase = [np.concatenate(a) for a in zip(*labels, strict=True)]
    matched = np.array([e["matched"] for e in entries], bool).reshape(256, 1)
    novel = np.array([e["data"]["novel"] for e in entries], bool).reshape(256, 1)
    mask = np.stack(
        (
            np.ones_like(y, bool),
            matched & (phase == 3),
            phase == 1,
            phase == 2,
            phase == 4,
            np.broadcast_to(novel, phase.shape),
        )
    )
    loss = np.einsum("sahpt,p->saht", (pred - y[:, None, :]) ** 2, W)
    gain = loss[:, 1:] - loss[:, :1]
    return np.einsum("skht,lht->sklh", gain, mask), mask.sum(-1), loss.mean(-1)


def analyze(num, den, loss, baseline):
    assert num.shape == (5, 2, 10, 6, 256) and den.shape == (5, 6, 256)
    rows, draws, profiles = {}, {}, {}
    for i, env in enumerate(("usual", "shifted")):
        s = slice(i * 128, (i + 1) * 128)
        rng = np.random.default_rng(SEEDS[i])
        n = num[..., s]
        d = den[..., s]
        a = np.zeros((cohorts.DRAWS, 2, 4, 2))
        b = np.zeros((cohorts.DRAWS, 2))
        for x, y in zip(n, d, strict=True):
            w = rng.multinomial(
                32, np.full(32, 1 / 32), size=(cohorts.DRAWS, 4)
            ).reshape(-1, 128)
            a += (w @ x[:, :4, :2].reshape(-1, 128).T).reshape(-1, 2, 4, 2)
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
    assert len(rows) == 32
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
    assert data.model.sha(path) == BASELINE
    base = json.loads(path.read_text())
    assert base["order"] == list(data.TRIALS)
    methods, index, keys = material(lock)
    errors, hashes, ids, totals = {}, {}, set(), []
    for i, n in enumerate(data.TRIALS):
        pred, err = forecasts(n, methods, index[i], keys[i])
        hashes[str(n)] = data.model.sha(data.PATHS[n])
        errors[str(n)] = err
        totals.append(risks(n, pred, ids, base["hashes"][i]))
        print(n, len(ids), file=sys.stderr, flush=True)
    assert len(ids) == 81920
    stats = analyze(*(np.stack(z) for z in zip(*totals, strict=True)), base)
    return {
        "run": 2779,
        "source": lock,
        "base": BASELINE,
        "training": read.LOCK,
        "regimes": hashes,
        "errors": errors,
        "draws": cohorts.DRAWS,
        "seeds": SEEDS,
        **stats,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), indent=2, sort_keys=True, allow_nan=False))
