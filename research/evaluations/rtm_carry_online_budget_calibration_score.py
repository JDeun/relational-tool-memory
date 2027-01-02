"""R3583–3588. Apply common learned rates to seven matched trust policies."""

import json

import numpy as np
import rtm_carry_online_budget_calibration as fit
import rtm_carry_online_budget_conflict as prior
import torch

study = prior.study
factor = study.factor
NAMES = prior.NAMES
SOURCE = factor.ROOT / "rtm-autoresearch-3568-conflict.json"
SEEDS = tuple(range(358801, 358807))


def apply(panel, cross, t, grid, rates):
    _, first, second, _, y, step, initial, last, _ = panel
    p, q = first[t], second[t]
    start = cross[0, t]
    target = y[:, None]
    late = np.arange(64) >= step[:, None, None]
    result = np.zeros((7, *p.shape))
    d = q - start
    u = np.asarray(rates)[grid[t]]
    assert np.isfinite(u).all() and u.min() >= 0 and u.max() <= 1
    baseline = (p - target) ** 2
    for mask, stage in ((~late, initial), (late, last)):
        x = stage[:, :, t]
        x = np.concatenate([x, np.ones_like(x[:, :1])], 1)
        result += mask * (
            baseline
            - (start - target) ** 2
            + 2 * (target - start) * d * u * x.mean(0)[..., None]
            - (d * u) ** 2 * (x * x).mean(0)[..., None]
        )
    # Independent direct prediction uses one rate for each seed and decision.
    direct = np.zeros_like(result)
    for f, g in zip(initial[:, :, t], last[:, :, t], strict=True):
        weight = np.where(late, g[..., None], f[..., None]) * u
        direct[:6] += baseline - ((1 - weight) * start + weight * q - target) ** 2
    direct[:6] /= len(initial)
    direct[6] = baseline - (start + u * d - target) ** 2
    np.testing.assert_allclose(direct, result, atol=1e-15, rtol=0)
    return result


def evaluate(panel, meta, cross, grid, rates, reference):
    n, _, _, w, *_ = panel
    rows = {}
    effects = []
    omitted = []
    for t, s in enumerate(factor.seal.SCHEDULES):
        raw = apply(panel, cross, t, grid, rates)
        values = (raw * w[t, :, :, None]).sum(2)
        for j, env in enumerate(("usual", "shifted")):
            sl = slice(128 * j, 128 * j + 128)
            for part, flag in meta[2].items():
                tag = f"{env}/{s}/{part}"
                row = values[:, sl][:, flag[sl]].mean(-1)
                rows[tag] = row
        effects.append(raw)
        if n == 3456:
            with np.load(study.prior.reader.PATH) as f:
                mass = study.old.reweight(f["grid"][t, ..., 5, 0], w[t])
            omitted.append((raw * mass[..., None]).sum(2).mean((1, 2)))
    full, guard = [
        np.stack([v for k, v in rows.items() if k.endswith("/all") == flag])
        for flag in (True, False)
    ]
    assert full.shape == (4, 7) and guard.shape == (20, 7)
    mean = full.mean(0)
    losses = (guard < 0).sum(0)
    old = reference["trials"][str(n)]
    wins = sum(
        row[0] > panel[-1][k]["internal"]
        for k, row in rows.items()
        if k.endswith("/all")
    )
    passed = mean[0] > max(*mean[1:], old["cutoff"], old["mean"][1][0])
    passed = passed and losses[0] <= sum(
        v["internal"] < 0 for k, v in panel[-1].items() if not k.endswith("/all")
    )
    reduced = np.mean(omitted, 0).tolist() if omitted else None
    if n == 3456:
        compare = json.loads(prior.SOURCE.read_text())["trials"][str(n)]["omitted"][0][
            0
        ]
        passed = passed and reduced[0] > compare
    return {
        "mean": mean.tolist(),
        "losses": losses.tolist(),
        "wins": int(wins),
        "pass": bool(passed),
        "omitted": reduced,
        "rows": {k: v.tolist() for k, v in rows.items()},
    }, effects


def infer(panel, raw, report, err, r, labels, samples, estimates, errors):
    n, _, _, w, *_ = panel
    for j, env in enumerate(("usual", "shifted")):
        sl = slice(j * 128, (j + 1) * 128)
        blocks = []
        for t, s in enumerate(factor.seal.SCHEDULES):
            key = f"{env}/{s}/all"
            row = report["rows"][key]
            args = [panel[-1][key]["internal"], row[1], row[5], row[6]]
            full = study.gains(panel, raw["cross"], t)[5]
            values = raw["observed"][t]
            diff = (values[0] - np.stack([full, values[1], values[5], values[6]])).mean(
                -1
            )
            group = []
            for h in range(sl.start, sl.stop, 32):
                part = slice(h, h + 32)
                x = study.joint.group(err[t, part], diff[:, part], w[t, part]).T
                y = study.prior.audit.pairs(err[t, part], diff[:, part])
                errors.append(abs(x - y).max())
                group.append(x)
            x = np.concatenate(group)
            errors.append(abs(x.mean(0) - (row[0] - np.asarray(args))).max())
            labels.extend(
                f"{n}/{env}/{s}/{k}" for k in ("whole", "direct", "relationOff", "full")
            )
            blocks.append(x)
        table = np.column_stack(blocks)
        estimates.extend(table.mean(0))
        counts = np.random.default_rng(SEEDS[2 * r + j]).multinomial(
            32, [1 / 32] * 32, (20000, 4)
        )
        samples.append(counts.reshape(20000, 128) @ table / 128)


def report():
    assert (
        factor.seal.sha(SOURCE)
        == "15ebc3b777a4ec53a2c4a9560bd1c77afa71bd21d23049856d9e7bf75a85cafc"
    )
    ref = json.loads(SOURCE.read_text())
    assert ref["source"] == factor.seal.sha(prior.SOURCE)
    data = json.loads(fit.PATH.read_text())
    assert data == json.loads(json.dumps(fit.fit()))
    old = study.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(study.prior.reader.PATH) as f:
        err = np.concatenate([old, f["grid"][None, ..., 5, 0]])
    labels = []
    samples = []
    estimates = []
    errors = []
    result = {k: {"trials": {}} for k in fit.FAMILIES}
    for r, (panel, meta) in enumerate(
        zip(study.prior.panels(), study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == factor.RUNS[r] and n not in data["trials"]
        cross = study.cross_predictions(r)
        num, lock = factor.alignment.SOURCES[r]
        src = factor.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
        assert factor.seal.sha(src) == lock
        with np.load(src) as f:
            steps, bit = f["steps"], (f["flips"] >> 5) & 1
        np.testing.assert_array_equal(steps[:, 6], panel[5])
        grid = fit.cells(
            panel[1], panel[2], cross[0], steps[:, 5] + 2, steps[:, 6], bit
        )
        # [0,1] must recover the registered R3568 hard-conflict policy.
        baseline, _ = evaluate(panel, meta, cross, grid["conflict"], [0.0, 1.0], ref)
        for k, v in baseline["rows"].items():
            errors.append(abs(np.array(v) - ref["trials"][str(n)]["rows"][k][1]).max())
        for name, z in result.items():
            row, values = evaluate(
                panel, meta, cross, grid[name], data["rates"][name], ref
            )
            z["trials"][n] = row
            if name == "observed":
                infer(
                    panel,
                    {"cross": cross, "observed": values},
                    row,
                    err[r],
                    r,
                    labels,
                    samples,
                    estimates,
                    errors,
                )
    for z in result.values():
        z["wins"] = sum(row["wins"] for row in z["trials"].values())
        z["pass"] = z["wins"] >= 8 and all(row["pass"] for row in z["trials"].values())
    assert max(errors) < 1e-15
    mat = np.column_stack(samples)
    points = np.asarray(estimates)
    assert mat.shape == (20000, 48) and len(set(labels)) == 48
    critical, low = study.joint.simultaneous.simultaneous(points, mat)
    assert low is not None
    se = mat.std(0, ddof=1)
    contrasts = {
        k: {"mean": float(points[i]), "lower": float(low[i]), "se": float(se[i])}
        for i, k in enumerate(labels)
    }
    return {
        "run": 3588,
        "training": factor.seal.sha(fit.PATH),
        "test": factor.seal.sha(SOURCE),
        "methods": NAMES,
        "primary": "observed",
        "families": result,
        "pass": result["observed"]["pass"],
        "contrasts": contrasts,
        "seeds": SEEDS,
        "draws": 20000,
        "positive": int((low > 0).sum()),
        "critical": critical,
        "maxError": float(max(errors)),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
