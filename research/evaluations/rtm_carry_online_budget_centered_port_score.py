"""R3949-3960. Test transfer of frozen, centered corrections and history specificity."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_centered_correction_score as local
import rtm_carry_online_budget_centered_export as export
import rtm_carry_online_budget_centered_port as port
import torch

score = local.score
base = local.base
swap = local.swap
sha = export.sha
ROOT = export.ROOT
SOURCE = ROOT / "rtm-autoresearch-3944-centered-score.json"
LOCK = "960aae8605df23942f9f5d5aeeacec102c0732c55d35e8f7aa611b511719f6c3"
INPUT = "ad2fa366354d62175adbba76190249347fbba0594904dcc0cc87940dc792b57e"
SEEDS = tuple(range(396001, 396007))
NAMES = ("internal", "direct", "relationOff", "linearized", "Qwen0.8B", "F", "first")
IDS = [1, 2, 3, 4]


def inputs():
    assert sha(SOURCE) == LOCK and sha(export.PATH) == INPUT
    data = export.build()
    with np.load(export.PATH) as z:
        assert set(z.files) == set(data)
        for k, value in data.items():
            np.testing.assert_array_equal(z[k], value)
    ref = json.loads(SOURCE.read_text())
    assert data["weights"].tolist() == ref["weights"]
    return data, ref


def read(name, data, folder=ROOT):
    path = folder / f"rtm-autoresearch-{port.FILES[name]}.npz"
    reader = port.reader.port
    revision = reader.size.REVISION if name == "2B" else reader.port.MODELS[name][0]
    with np.load(path) as z:
        assert str(z["backbone"]) == name and str(z["revision"]) == revision
        assert str(z["input"]) == INPUT and tuple(z["names"]) == (
            "internal",
            "relationOff",
            "linearized",
        )
        np.testing.assert_array_equal(z["weights"], data["weights"])
        np.testing.assert_array_equal(z["ordinary"], [6, 0])
        for field in (
            "init",
            "setup",
            "seconds",
            "wall",
            "mixed",
            "compact",
            "checks",
            "off_error",
            "scale",
        ):
            assert np.isfinite(z[field]).all()
        assert z["seconds"].shape == (5, 3) and z["checks"].shape == (5, 6)
        assert (
            (z["seconds"] > 0).all()
            and (z["setup"] > 0).all()
            and float(z["scale"]) > 0
        )
        err = max(float(z["checks"].max()), float(z["off_error"].max()))
        x, w = data["x"], data["w"]
        y = z["scores"]
        assert y.shape == (5, 3, len(x), 4) and int(z["unique"]) == len(x)
        assert err < 1e-8 and np.isfinite(y).all() and not y[:, 1].any()
        matrix = (
            w[:, 0, None] @ z["mixed"] @ w[:, 1, None].swapaxes(-1, -2) / z["scale"]
        )
        np.testing.assert_allclose(matrix, z["compact"], rtol=0, atol=1e-10)
        expected = np.einsum("bi,skij,bj->sbk", x[:, 0], matrix, x[:, 1])
        np.testing.assert_allclose(expected, y[:, 2], rtol=0, atol=1e-10)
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
                "scale",
            )
        }
    return y[..., local.training.dual.SLOTS], dict(meta, sha256=sha(path), maxError=err)


def context():
    data, ref = inputs()
    with patch.object(base, "training", local.training):
        _, features, original, rates, hashes = base.load(False)
    assert hashes == ref["weights"]
    np.testing.assert_array_equal(data["x"].reshape(-1, 16), features["x"])
    assert sha(base.TABLE) == base.TABLE_LOCK
    external = json.loads(base.TABLE.read_text())
    table = np.array(external["development"]["direction"]["beta"])
    old = score.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(score.prior.reader.PATH) as z:
        errs = np.concatenate([old, z["grid"][None, ..., 5, 0]])
    examples = []
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        assert panel[0] == meta[0] == score.factor.RUNS[i]
        local_gains = [
            base.effects(features, panel, original, rates, i, t, table)[0][0]
            for t in range(2)
        ]
        examples.append((panel, meta, local_gains))
    return data, ref, features, original, rates, external, table, errs, examples


def candidate(name, ctx, values, check):
    _, ref, features, original, local_rates, external, table, errs, examples = ctx
    rates = local_rates.copy()
    rates[:, [0, 5, 4]] = 1 / (1 + 0.25 * np.exp(np.clip(-2 * values, -700, 700)))
    np.testing.assert_allclose(
        base.signed(rates[:, [0, 5, 4]]), np.tanh(values), rtol=0, atol=4e-15
    )
    raw = base.signed(rates[:, swap.IDS])
    assert not raw[:, 2].any()
    results = {}
    mu = []
    samples = []
    audit = []
    labels = []
    swaps = {}
    for i, (panel, meta, local_gains) in enumerate(examples):
        n = panel[0]
        weights = panel[3]
        rows = {}
        gains = []
        for t, schedule in enumerate(score.factor.seal.SCHEDULES):
            new, error = base.effects(features, panel, original, rates, i, t, table)
            g = np.stack(
                [new[0], new[1], new[5], new[4], local_gains[t], new[9], new[10]]
            )
            switched, _, other = swap.compare(panel, i, t, features, raw, table)
            audit.extend([error, other])
            gains.append(g.mean(-1))
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(j * 128, (j + 1) * 128)
                weighted = (g[:, sl] * weights[t, sl, :, None]).sum(2)
                for part, mask in meta[2].items():
                    k = f"{env}/{schedule}/{part}"
                    row = weighted[:, mask[sl]].mean(-1)
                    source = np.array(ref["trials"][str(n)]["rows"][k])
                    audit.append(
                        abs(row[[1, 2, 4, 5, 6]] - source[[1, 5, 0, 9, 10]]).max()
                    )
                    own, moved = switched[:, :, sl][:, :, mask[sl]].mean(-1)
                    audit.append(abs(own - row[:3]).max())
                    gap = own - moved
                    assert gap[2] == 0
                    tag = f"{n}/{k}"
                    if check:
                        audit.append(abs(row[[0, 3]] - source[[0, 4]]).max())
                        audit.append(abs(gap - ref["swaps"]["gaps"][tag]).max())
                    swaps[tag] = gap.tolist()
                    rows[k] = row
        for j, env in enumerate(("usual", "shifted")):
            cols = []
            for t, schedule in enumerate(score.factor.seal.SCHEDULES):
                blocks = []
                k = f"{env}/{schedule}/all"
                diff = gains[t][:1] - gains[t][IDS]
                for h in range(128 * j, 128 * (j + 1), 32):
                    sl = slice(h, h + 32)
                    e = errs[i, t, sl]
                    x = score.study.joint.group(e, diff[:, sl], weights[t, sl]).T
                    np.testing.assert_allclose(
                        x, score.prior.audit.pairs(e, diff[:, sl]), rtol=0, atol=1e-14
                    )
                    blocks.append(x)
                b = np.concatenate(blocks)
                audit.append(abs(b.mean(0) - (rows[k][0] - rows[k][IDS])).max())
                cols.append(b)
                labels.extend(f"{name}/{n}/{env}/{schedule}/{NAMES[m]}" for m in IDS)
            paired = np.column_stack(cols)
            # Same draws across models, paired schedules and controls.
            draws = np.random.default_rng(SEEDS[2 * i + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            mu.extend(paired.mean(0))
            samples.append(draws.reshape(20000, 128) @ paired / 128)
        full, guards = [
            np.stack([v for k, v in rows.items() if k.endswith("/all") == flag])
            for flag in (True, False)
        ]
        assert full.shape == (4, 7) and guards.shape == (20, 7)
        avg = full.mean(0)
        losses = (guards < 0).sum(0)
        protected = (
            [float(rows[f"shifted/{s}/change"][0]) for s in score.factor.seal.SCHEDULES]
            if n == 3456
            else []
        )
        passed = (
            avg[0] > max(avg[[1, 2, 3, 5, 6]])
            and avg[0] * 1e6 >= external["developmentTargets"][i]
            and losses[0] <= losses[2]
            and all(x >= 0 for x in protected)
        )
        results[n] = {
            "rows": {k: r.tolist() for k, r in rows.items()},
            "mean": avg.tolist(),
            "losses": losses.tolist(),
            "protected": protected,
            "wins": (full[:, :1] > full).sum(0).tolist(),
            "pass": bool(passed),
        }
    gaps = np.array([v for k, v in swaps.items() if k.endswith("/all")])
    effects = np.column_stack([gaps[:, 0], gaps[:, 0] - gaps[:, 1]])
    counts = (effects > 0).sum(0)
    averages = effects.reshape(3, 4, 2).mean(1)
    wins = np.array([r["wins"] for r in results.values()]).sum(0)
    ok = bool(
        (wins[1:3] >= 8).all()
        and all(r["pass"] for r in results.values())
        and (counts >= 8).all()
        and (averages > 0).all()
    )
    assert len(labels) == 48 and len(swaps) == 72 and max(audit) < 2e-15
    doc = {
        "trials": results,
        "wins": wins.tolist(),
        "swaps": {
            "counts": counts.tolist(),
            "averages": averages.tolist(),
            "gaps": swaps,
        },
        "maxError": float(max(audit)),
        "pointCriteria": ok,
    }
    return doc, labels, mu, np.column_stack(samples)


def report(check):
    ctx = context()
    if check:
        raw = []
        for seed in local.training.dual.train.SEEDS:
            with np.load(local.training.output(seed)) as z:
                raw.append(z["scores"][[0, 5, 4]])
        row, _, _, _ = candidate("local", ctx, np.stack(raw), True)
        assert row["swaps"]["counts"] == ctx[1]["swaps"]["counts"]
        print("R3944 rows and swaps", row["maxError"])
        return
    models = {}
    labels = []
    points = []
    samples = []
    for name in port.FILES:
        values, meta = read(name, ctx[0])
        row, keys, mu, draw = candidate(name, ctx, values, False)
        labels.extend(keys)
        points.extend(mu)
        samples.append(draw)
        models[name] = dict(row, metadata=meta)
    matrix = np.column_stack(samples)
    point = np.array(points)
    assert len(set(labels)) == 144 and matrix.shape == (20000, 144)
    critical, lower = score.study.joint.simultaneous.simultaneous(point, matrix)
    sd = matrix.std(0, ddof=1)
    if lower is not None:
        z = np.percentile(((matrix - point) / sd).max(1), 95)
        np.testing.assert_allclose(lower, point - sd * z, atol=1e-15, rtol=0)
    contrasts = {
        k: {
            "point": float(point[i]),
            "se": float(sd[i]),
            "lower": None if lower is None else float(lower[i]),
        }
        for i, k in enumerate(labels)
    }
    for name, row in models.items():
        count = {
            m: sum(
                k.startswith(name + "/")
                and k.endswith("/" + m)
                and (v["lower"] or 0) > 0
                for k, v in contrasts.items()
            )
            for m in NAMES[1:5]
        }
        row["positive"] = count
        row["pass"] = bool(
            row["pointCriteria"] and count["direct"] and count["relationOff"]
        )
    doc = {
        "run": 3960,
        "registration": "db2d30d5",
        "input": INPUT,
        "local": LOCK,
        "names": NAMES,
        "models": models,
        "critical": critical,
        "draws": 20000,
        "seeds": SEEDS,
        "contrasts": contrasts,
        "pass": ctx[1]["pass"] and all(row["pass"] for row in models.values()),
    }
    print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--verify", choices=tuple(port.FILES))
    args = p.parse_args()
    if args.verify:
        print(json.dumps(read(args.verify, inputs()[0])[1], sort_keys=True))
    else:
        report(args.check)
