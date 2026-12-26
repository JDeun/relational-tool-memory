"""R3596–3608. Rebuild matched cause-update rates and simultaneous paired contrasts."""

import json

import numpy as np
import rtm_carry_online_budget_calibration_score as calibrated
import rtm_carry_online_budget_component as train
import torch

study = train.study
prior = study.prior
factor = study.factor
SEEDS = tuple(range(360801, 360807))
NAMES = (*train.NAMES, "hidden")
SOURCE = factor.ROOT / "rtm-autoresearch-3588-calibration-score.json"


def predictions(check=False):
    doc = train.inputs()
    with np.load(train.PATH) as f:
        assert set(f.files) == set(doc)
        for key, row in doc.items():
            np.testing.assert_array_equal(f[key], row)
    batch, locks = train.training()
    batch_hash = train.batch_key(batch)
    scores = []
    hashes = []
    with np.load(train.fit.base.rank.PATH) as rank:
        h = rank["h"][3] / rank["scale"]
    for seed in train.SEEDS:
        path = train.output(seed)
        if check and not path.exists():
            continue
        assert path.with_suffix(".json").is_file()
        with np.load(path) as z:
            assert str(z["input"]) == train.model.sha(train.PATH) and tuple(
                z["training"]
            ) == tuple(locks)
            assert int(z["seed"]) == seed and z["ordinary"].tolist() == [6, 0]
            np.testing.assert_array_equal(z["batch"], batch_hash)
            np.testing.assert_array_equal(
                z["order"].ravel(), np.random.default_rng(seed).permutation(2560)
            )
            for k in train.fit.base.FIT:
                assert (
                    z["loss_" + k].shape == (640,) and np.isfinite(z["loss_" + k]).all()
                )
            assert (
                max(z["audit"].max(), z["hiddenAudit"].max()) < 1e-8
                and not z["relationOff"].any()
            )
            prior.cause.checks.validate_readers(
                {**z, **{"test_" + k: z[k] for k in train.NAMES}}, "test", doc["x"], h
            )
            raw = np.stack([z[k] for k in NAMES])
            assert raw.shape == (7, len(doc["x"])) and np.isfinite(raw).all()
            same = doc["x"][:, 12] == 0
            np.testing.assert_allclose(raw[0, same], raw[6, same], atol=1e-9, rtol=0)
            scores.append(1 / (1 + 0.25 * np.exp(-2 * raw)))
            hashes.append(factor.seal.sha(path))
    assert scores and (check or len(scores) == 5)
    return doc, np.stack(scores), hashes


def stages(data, scores, n):
    for stage in train.rewrite.STAGES:
        key = f"{n}_{stage}"
        use = data[key + "_use"]
        idx = data[key + "_index"]
        x = scores[:, :, idx].reshape(*scores.shape[:2], 2, -1, 9)
        assert x.shape[3] == use.sum()
        if stage == "initial":
            assert use.all()
            first = x
            last = first.copy()
        else:
            last[:, :, :, use] = x
    assert (first[:, 5] == 0.8).all() and (last[:, 5] == 0.8).all()
    return first, last


def policy(panel, cross, t, rates, grid, calibration):
    _, p, q, _, y, when, *_ = panel
    start = cross[0, t]
    delta = q[t] - start
    error = start - y[:, None]
    baseline = (p[t] - y[:, None]) ** 2
    late = np.arange(64) >= when[:, None, None]
    a, b = [x[:, :, t] for x in rates]
    gain = np.zeros((len(NAMES), *start.shape))
    for f, g in zip(a, b, strict=True):
        u = np.where(late, g[..., None], f[..., None])
        gain += baseline - (error + u * delta) ** 2
    gain /= len(a)
    ref = np.zeros_like(gain)
    for x, mask in ((a, ~late), (b, late)):
        ref += mask * (
            baseline
            - error**2
            - 2 * error * delta * x.mean(0)[..., None]
            - delta**2 * (x * x).mean(0)[..., None]
        )
    np.testing.assert_allclose(ref, gain, rtol=0, atol=1e-15)
    mult = np.array(calibration)[grid[t]]
    fixed = baseline - (error + mult * delta) ** 2
    return np.concatenate([gain, fixed[None]])


def paired(err, weights, gain, target):
    diffs = (gain[0] - gain[[1, 5, 6, 7]]).mean(-1)
    blocks = []
    for h in range(0, 128, 32):
        sl = slice(h, h + 32)
        block = study.joint.group(err[sl], diffs[:, sl], weights[sl]).T
        np.testing.assert_allclose(
            block, prior.audit.pairs(err[sl], diffs[:, sl]), atol=1e-15, rtol=0
        )
        blocks.append(block)
    x = np.concatenate(blocks)
    np.testing.assert_allclose(
        x.mean(0), target[0] - target[[1, 5, 6, 7]], atol=1e-15, rtol=0
    )
    return x


def report():
    sha = factor.seal.sha
    assert (
        sha(SOURCE)
        == "74d690aa66c7b1a9a5876f1c8ad0e985b06ec236a929015ebae209a9a6261add"
    )
    r = json.loads(SOURCE.read_text())
    assert r["training"] == sha(calibrated.fit.PATH) and r["test"] == sha(
        calibrated.SOURCE
    )
    calibration = json.loads(calibrated.fit.PATH.read_text())["rates"]["observed"]
    conflict = json.loads(calibrated.SOURCE.read_text())
    assert conflict["source"] == sha(calibrated.prior.SOURCE)
    previous = json.loads(calibrated.prior.SOURCE.read_text())
    data, values, hashes = predictions()
    early = prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(prior.reader.PATH) as f:
        errors = np.concatenate([early, f["grid"][None, ..., 5, 0]])
    points = []
    samples = []
    labels = []
    checks = []
    trials = {}
    wins = improved = 0
    passed = True
    for i, (panel, meta) in enumerate(
        zip(prior.panels(), study.old.metadata(), strict=True)
    ):
        n, p, q, w, *_ = panel
        assert n == meta[0] == factor.RUNS[i]
        ref = r["families"]["observed"]["trials"][str(n)]
        old = previous["trials"][str(n)]
        cross = study.cross_predictions(i)
        num, lock = factor.alignment.SOURCES[i]
        path = factor.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
        assert sha(path) == lock
        with np.load(path) as d:
            steps = d["steps"]
            bit = (d["flips"] >> 5) & 1
        grid = calibrated.fit.cells(p, q, cross[0], steps[:, 5] + 2, steps[:, 6], bit)[
            "observed"
        ]
        rates = stages(data, values, n)
        effects = [policy(panel, cross, t, rates, grid, calibration) for t in range(2)]
        rows = {}
        for j, env in enumerate(("usual", "shifted")):
            sl = slice(j * 128, (j + 1) * 128)
            blocks = []
            for t, s in enumerate(factor.seal.SCHEDULES):
                gain = effects[t][:, sl]
                scores = (gain * w[t, sl, :, None]).sum(2)
                for part, mask in meta[2].items():
                    tag = f"{env}/{s}/{part}"
                    row = scores[:, mask[sl]].mean(-1)
                    checks.extend(
                        [
                            abs(row[5] - old["rows"][tag][1][5]),
                            abs(row[7] - ref["rows"][tag][6]),
                        ]
                    )
                    rows[tag] = row
                tag = f"{env}/{s}/all"
                blocks.append(paired(errors[i, t, sl], w[t, sl], gain, rows[tag]))
                labels.extend(
                    f"{n}/{env}/{s}/{key}"
                    for key in ("direct", "relationOff", "hidden", "calibrated")
                )
            x = np.column_stack(blocks)
            points.extend(x.mean(0))
            counts = np.random.default_rng(SEEDS[2 * i + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            samples.append(counts.reshape(20000, 128) @ x / 128)
        full, guard = [
            np.stack([v for k, v in rows.items() if k.endswith("/all") == flag])
            for flag in (True, False)
        ]
        assert full.shape == (4, 8) and guard.shape == (20, 8)
        better = [
            int(
                sum(
                    v[0] > old["rows"][k][route][0]
                    for k, v in rows.items()
                    if k.endswith("/all")
                )
            )
            for route in (0, 1)
        ]
        wins += better[0]
        improved += better[1]
        mean = full.mean(0)
        loss = (guard < 0).sum(0)
        threshold = max(*mean[1:], ref["mean"][0], conflict["trials"][str(n)]["cutoff"])
        ok = mean[0] > threshold and loss[0] <= old["losses"][0][0]
        reduced = None
        if n == 3456:
            reduced = np.mean(
                [
                    (g * study.old.reweight(errors[i, t], w[t])[..., None])
                    .sum(2)
                    .mean((1, 2))
                    for t, g in enumerate(effects)
                ],
                0,
            ).tolist()
            ok = ok and reduced[0] > old["omitted"][0][0]
        passed = passed and bool(ok)
        trials[n] = {
            "mean": mean.tolist(),
            "losses": loss.tolist(),
            "wins": better[0],
            "vsCause": better[1],
            "pass": bool(ok),
            "threshold": float(threshold),
            "omitted": reduced,
            "rows": {k: v.tolist() for k, v in rows.items()},
        }
    assert len(checks) == 144 and max(checks) < 1e-15
    draws = np.column_stack(samples)
    mu = np.array(points)
    assert draws.shape == (20000, 48) and len(set(labels)) == 48
    critical, lo = study.joint.simultaneous.simultaneous(mu, draws)
    assert lo is not None
    se = draws.std(0, ddof=1)
    contrasts = {
        k: {"mean": float(mu[i]), "se": float(se[i]), "lower": float(lo[i])}
        for i, k in enumerate(labels)
    }
    return {
        "run": 3608,
        "source": sha(SOURCE),
        "weights": hashes,
        "methods": (*NAMES, "calibrated"),
        "pass": passed and wins >= 8,
        "wins": wins,
        "vsCause": improved,
        "seeds": SEEDS,
        "draws": 20000,
        "critical": critical,
        "trials": trials,
        "maxError": float(max(checks)),
        "contrasts": contrasts,
        "positive": int((lo > 0).sum()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
