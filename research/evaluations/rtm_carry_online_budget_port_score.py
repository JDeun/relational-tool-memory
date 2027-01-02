"""R3529–3540. Compare transferred trust updates with paired history inference."""

import json
import sys

import numpy as np
import rtm_carry_online_budget_port as port
import rtm_carry_online_budget_port_export as export
import rtm_carry_online_budget_rewrite_score as score
import torch

experiment = score.experiment
prior = score.old.prior
joint = prior.seal.joint
sha = experiment.model.sha
ROOT = export.PATH.parent
SEEDS = tuple(range(354001, 354007))
IDS = [score.names.index(k) for k in port.reader.NAMES]


def local():
    assert (
        sha(experiment.PATH)
        == "a991b9b6ad5ae7ad687fc3081a9b98ae2687b497b879f531fb034dfaea2142cf"
    )
    assert sha(export.PATH) == port.LOCK
    groups = experiment.build()
    inputs, index = export.build(groups)
    with np.load(export.PATH) as z:
        for key, v in inputs.items():
            np.testing.assert_array_equal(v, z[key])
    with np.load(experiment.PATH) as f:
        base = dict(f)
    np.testing.assert_array_equal(base["weights"], inputs["weights"])
    for n in (3086, 3246, 3456):
        score.rates(base, groups, n, "fixed")
    return groups, inputs, index, base


def load(name, inputs):
    path = ROOT / f"rtm-autoresearch-{port.FILES[name]}.npz"
    ref = port.reader.port
    revision = ref.size.REVISION if name == "2B" else ref.port.MODELS[name][0]
    with np.load(path) as z:
        assert str(z["backbone"]) == name and str(z["revision"]) == revision
        assert str(z["input"]) == port.LOCK and tuple(z["names"]) == port.reader.NAMES
        np.testing.assert_array_equal(z["weights"], inputs["weights"])
        np.testing.assert_array_equal(z["ordinary"], [6, 0])
        error = max(float(z["off_error"].max()), float(z["checks"].max()))
        raw = z["scores"]
        assert error < 1e-8 and np.isfinite(raw).all() and not raw[:, 1].any()
        x, w = inputs["x"], inputs["w"]
        assert raw.shape == (5, 3, len(x), 4) and int(z["unique"]) == len(x)
        matrix = (
            w[:, 0, None] @ z["mixed"] @ w[:, 1, None].swapaxes(-1, -2) / z["scale"]
        )
        np.testing.assert_allclose(matrix, z["compact"], atol=1e-10, rtol=0)
        linear = np.einsum("bi,skij,bj->sbk", x[:, 0], matrix, x[:, 1])
        np.testing.assert_allclose(linear, raw[:, 2], atol=1e-10, rtol=0)
        meta = {
            k: z[k].tolist()
            for k in (
                "init",
                "setup",
                "seconds",
                "wall",
                "revision",
                "mapped",
                "ordinary",
                "names",
            )
        }
    return raw[..., 3], {**meta, "sha256": sha(path), "maxError": error}


def transfer(groups, index, base, raw):
    bank = base.copy()
    for (key, arm), idx in index.items():
        tag = key + "_" + arm
        bank[tag] = base[tag].copy()
        bank[tag][:, IDS] = raw[:, :, idx]
    # Original fixed outputs were checked on their own backbone in local().
    refs = {k: (x, bank[k + "_fixed"], use) for k, (x, _, use) in groups.items()}
    return bank, refs


def trial(panel, mask, bank, refs):
    n = panel[0]
    record = {}
    rates = {}
    for arm in experiment.ARMS:
        rates[arm] = score.rates(bank, refs, n, arm)
        rows, omitted = score.evaluate(panel, mask, *rates[arm])
        full, guard = [
            np.stack([v for k, v in rows.items() if k.endswith("/all") == flag])
            for flag in (True, False)
        ]
        assert full.shape == (4, 6) and guard.shape == (20, 6)
        record[arm] = {
            "mean": full.mean(0).tolist(),
            "losses": (guard < 0).sum(0).tolist(),
            "omitted": omitted,
            "rows": {k: v.tolist() for k, v in rows.items()},
        }
    a, b = record["fixed"], record["updated"]
    wins = sum(
        v[0] > a["rows"][k][0] for k, v in b["rows"].items() if k.endswith("/all")
    )
    passed = (
        b["mean"][0] > max(a["mean"][0], *[b["mean"][j] for j in (1, 3, 4, 5)])
        and b["losses"][0] <= a["losses"][0]
        and (n != 3456 or b["omitted"][0] > a["omitted"][0])
    )
    return {**record, "wins": wins, "pass": passed}, rates


def differences(panel, rates, t):
    _, p, q, _, y, when, *_ = panel
    after = np.arange(64) >= when[:, None, None]
    delta = q[t] - p[t]
    linear = 2 * (y[:, None] - p[t]) * delta
    square = delta**2
    result = np.zeros((4, 256, 9))
    for i, keep in enumerate((~after, after)):
        a = rates["fixed"][i][:, 0, t]
        b = rates["updated"][i][:, :, t]
        x = np.stack([b[:, 0], a, b[:, 1], b[:, 5]], axis=1)
        result += x.mean(0) * (linear * keep).mean(-1) - (x**2).mean(0) * (
            square * keep
        ).mean(-1)
    return result[:1] - result[1:]


def inference(trials, values):
    old = prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(prior.reader.PATH) as f:
        err = np.concatenate([old, f["grid"][None, ..., 5, 0]])
    assert err.shape == (3, 2, 256, 9)
    samples = []
    labels = []
    estimates = []
    errors = []
    for r, (panel, by_name) in enumerate(values):
        n, _, _, w, *_ = panel
        for j, env in enumerate(("usual", "shifted")):
            cols = []
            for t, s in enumerate(prior.seal.SCHEDULES):
                tag = f"{env}/{s}/all"
                for name, rates in by_name.items():
                    table = trials[name]["trials"][n]
                    a = table["fixed"]["rows"][tag]
                    b = table["updated"]["rows"][tag]
                    expected = b[0] - np.array([a[0], b[1], b[5]])
                    effects = differences(panel, rates, t)
                    blocks = []
                    for h in range(128 * j, 128 * j + 128, 32):
                        sl = slice(h, h + 32)
                        e = err[r, t, sl]
                        g = effects[:, sl]
                        block = joint.group(e, g, w[t, sl]).T
                        errors.append(abs(block - prior.audit.pairs(e, g)).max())
                        blocks.append(block)
                    x = np.concatenate(blocks)
                    errors.append(abs(x.mean(0) - expected).max())
                    cols.append(x)
                    labels.extend(
                        f"{name}/{n}/{env}/{s}/{key}"
                        for key in ("fixed", "direct", "relationOff")
                    )
            x = np.column_stack(cols)
            counts = np.random.default_rng(SEEDS[2 * r + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            estimates.extend(x.mean(0))
            samples.append(counts.reshape(20000, 128) @ x / 128)
    points = np.asarray(estimates)
    draws = np.column_stack(samples)
    assert (
        draws.shape == (20000, 108) and len(set(labels)) == 108 and max(errors) < 1e-15
    )
    critical, low = joint.simultaneous.simultaneous(points, draws)
    assert low is not None
    se = draws.std(0, ddof=1)
    result = {
        k: {"mean": float(points[i]), "se": float(se[i]), "lower": float(low[i])}
        for i, k in enumerate(labels)
    }
    return {
        "maxError": float(max(errors)),
        "critical": critical,
        "contrasts": result,
        "positive": int((low > 0).sum()),
    }


def report(check=False):
    groups, inputs, index, base = local()
    banks = {}
    trials = {}
    if check:
        raw = np.full((5, 3, len(inputs["x"])), np.nan)
        for (key, arm), idx in index.items():
            raw[:, :, idx] = base[key + "_" + arm][:, IDS]
        assert np.isfinite(raw).all()
        ref = json.loads(
            (ROOT / "rtm-autoresearch-3524-rewrite-score.json").read_text()
        )
    for name in port.FILES:
        if check:
            info = {}
        else:
            raw, info = load(name, inputs)
        banks[name] = transfer(groups, index, base, raw)
        trials[name] = {"source": info, "trials": {}}
    values = []
    for panel, meta in zip(prior.panels(), score.old.metadata(), strict=True):
        n = panel[0]
        assert n == meta[0]
        by_name = {}
        for name, bank in banks.items():
            record, rates = trial(panel, meta[2], *bank)
            if check:
                for arm in experiment.ARMS:
                    for k, v in record[arm]["rows"].items():
                        np.testing.assert_allclose(
                            v, ref["trials"][str(n)][arm]["rows"][k], atol=1e-15, rtol=0
                        )
            trials[name]["trials"][n] = record
            by_name[name] = rates
        values.append((panel, by_name))
    for data in trials.values():
        rows = list(data["trials"].values())
        data["wins"] = sum(r["wins"] for r in rows)
        data["pass"] = data["wins"] >= 8 and all(r["pass"] for r in rows)
        if check:
            assert data["wins"] == ref["wins"] and data["pass"] == ref["pass"]
    stats = inference(trials, values)
    if check:
        print("R3524 replay and inference checks passed", stats["maxError"])
        return
    return {
        "run": 3540,
        "models": trials,
        "methods": score.names,
        "seeds": SEEDS,
        "draws": 20000,
        "input": port.LOCK,
        "pass": sum(v["pass"] for v in trials.values()) >= 2,
        **stats,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1:] == ["--check"]:
        report(True)
    else:
        print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
