"""R3762-3776. Immediate and held reliance from one pass over the same writes."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_component_score as score
import rtm_carry_online_budget_two_rates as train
import torch

PATH = train.train.ROOT / "rtm-autoresearch-3732-accumulated-score.json"
LOCK = "3fb86c0ab574ffe789bccb5ebce4460169b76fcc35d21e34653a77d52dae691c"
SEEDS = tuple(range(377601, 377607))
NAMES = (*train.NAMES, "R3732")
IDS = [1, 5, 6, 9]
sha = train.model.sha


def load(check):
    assert sha(PATH) == LOCK
    ref = json.loads(PATH.read_text())
    batch, locks, features = train.prepare()
    sig = train.base.batch_key(batch)
    with np.load(train.fit.base.rank.PATH) as f:
        h = f["h"] / f["scale"]
    xs = []
    hashes = []
    for i, seed in enumerate(train.train.SEEDS):
        old = train.previous.output(seed)
        assert sha(old) == ref["weights"][i]
        with np.load(old) as prev:
            order = prev["order"]
            original = prev["internal"]
        if check:
            x = np.broadcast_to(original[None, :, None], (6, len(original), 2)).copy()
            x[5] = 0
        else:
            file = train.output(seed)
            assert file.with_suffix(".json").is_file()
            with np.load(file) as z:
                assert tuple(z["slots"]) == train.SLOTS and tuple(
                    z["training"]
                ) == tuple(locks)
                assert int(z["seed"]) == seed and str(z["input"]) == sha(
                    train.train.PATH
                )
                np.testing.assert_array_equal(z["batch"], sig)
                np.testing.assert_array_equal(z["order"], order)
                assert z["ordinary"].tolist() == [6, 0] and z["audit"].max() < 1e-8
                for kind in train.fit.base.FIT:
                    loss = z["loss_" + kind]
                    assert loss.shape == (640,) and np.isfinite(loss).all()
                train.verify(z, features["x"], h)
                x = z["scores"]
            hashes.append(sha(file))
        a, b = x[0].T
        extra = np.stack(
            [
                np.stack(pair, -1)
                for pair in ((a, a), (b, b), (b, a), (original, original))
            ]
        )
        xs.append(np.concatenate([x, extra]))
    values = np.stack(xs)
    assert values.shape == (5, 10, 6971, 2)
    rates = 1 / (1 + 0.25 * np.exp(-2 * values))
    assert (rates[:, :, :, 0][:, 5] == 0.8).all() and (
        rates[:, :, :, 1][:, 5] == 0.8
    ).all()
    return ref, features, rates, hashes


def effects(data, panel, rates, i, t):
    n, p, q, _, y, next_step, *_ = panel
    num, lock = score.factor.alignment.SOURCES[i]
    source = train.train.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
    assert sha(source) == lock
    with np.load(source) as f:
        steps = f["steps"]
    u = steps[:, 5] + 2
    v = steps[:, 6]
    np.testing.assert_array_equal(next_step, v)
    np.testing.assert_array_equal(data[f"{n}_refresh_use"], v > u)
    ab = score.study.cross_predictions(i)[0, t]
    target = y[:, None]
    delta = q[t] - ab
    times = np.arange(64)
    refresh = (v > u)[:, None] & (times >= v[:, None])
    live = times >= u[:, None]
    immediate = (times == u[:, None]) | (refresh & (times == v[:, None]))
    assert not np.where(live[:, None], 0, ab - p[t]).any()
    assert not np.where(live[:, None], 0, delta).any()
    before = (p[t] - target) ** 2
    offset = before - (ab - target) ** 2
    linear = 2 * (target - ab) * delta
    square = delta**2
    g = np.zeros((10, *ab.shape))
    stages = [score.stages(data, rates[..., c], n) for c in range(2)]
    for j, mask in enumerate((live & ~refresh, refresh)):
        for c, current in enumerate((immediate, ~immediate)):
            alpha = stages[c][j][:, :, t]
            g += (mask & current)[:, None] * (
                offset
                + linear * alpha.mean(0)[..., None]
                - square * (alpha**2).mean(0)[..., None]
            )
    # Separate clock reconstruction and literal squared losses for every order.
    onset = np.maximum(u[:, None], np.where(times >= v[:, None], v[:, None], -1))
    now = times == onset
    assert np.array_equal(immediate, now)
    np.testing.assert_array_equal(np.where(onset > u[:, None], True, False), refresh)
    raw = np.zeros_like(g)
    for order in range(5):
        for j, when in enumerate((onset == u[:, None], onset != u[:, None])):
            chosen = np.where(
                now[:, None],
                stages[0][j][order, :, t, ..., None],
                stages[1][j][order, :, t, ..., None],
            )
            forecast = ab + delta * chosen
            raw += when[:, None] * (before - (target - forecast) ** 2) / 5
    error = float(abs(raw - g).max())
    assert error < 2e-15
    return g, error


def report(check):
    ref, features, rates, hashes = load(check)
    old = score.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(score.prior.reader.PATH) as f:
        errs = np.concatenate([old, f["grid"][None, ..., 5, 0]])
    trials = {}
    audit = []
    samples = []
    mu = []
    labels = []
    wins = 0
    hold = 0
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == score.factor.RUNS[i]
        weights = panel[3]
        rows = {}
        refrows = ref["trials"][str(n)]["rows"]
        gains = []
        for t, schedule in enumerate(score.factor.seal.SCHEDULES):
            g, error = effects(features, panel, rates, i, t)
            gains.append(g.mean(-1))
            audit.append(error)
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(j * 128, (j + 1) * 128)
                values = (g[:, sl] * weights[t, sl, :, None]).sum(2)
                for part, mask in meta[2].items():
                    k = f"{env}/{schedule}/{part}"
                    row = values[:, mask[sl]].mean(-1)
                    audit.extend(abs(row[[9, 5]] - np.array(refrows[k])[[0, 5]]))
                    if check:
                        np.testing.assert_allclose(
                            np.delete(row, 5), row[9], atol=1e-15, rtol=0
                        )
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
                labels.extend(f"{n}/{env}/{schedule}/{NAMES[m]}" for m in IDS)
            paired = np.column_stack(cols)
            ns = np.random.default_rng(SEEDS[2 * i + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            mu.extend(paired.mean(0))
            samples.append(ns.reshape(20000, 128) @ paired / 128)
        full, guards = [
            np.stack([v for k, v in rows.items() if k.endswith("/all") == flag])
            for flag in (True, False)
        ]
        assert full.shape == (4, 10) and guards.shape == (20, 10)
        avg = full.mean(0)
        losses = (guards < 0).sum(0)
        protected = (
            [float(rows[f"shifted/{s}/change"][0]) for s in score.factor.seal.SCHEDULES]
            if n == 3456
            else []
        )
        ok = (
            avg[0] > max(avg[1:])
            and losses[0] <= losses[-1]
            and all(x >= 0 for x in protected)
        )
        counts = (full[:, :1] > full).sum(0)
        wins += int(counts[-1])
        hold += int(counts[6])
        trials[n] = {
            "mean": avg.tolist(),
            "losses": losses.tolist(),
            "wins": counts.tolist(),
            "protected": protected,
            "pass": bool(ok),
            "rows": {k: v.tolist() for k, v in rows.items()},
        }
    matrix = np.column_stack(samples)
    point = np.array(mu)
    assert len(set(labels)) == 48 and matrix.shape == (20000, 48) and max(audit) < 2e-15
    critical, lo = score.study.joint.simultaneous.simultaneous(point, matrix)
    if check:
        assert lo is None and not wins and not hold
        print("R3732 replay and equal rates", max(audit))
        return
    se = matrix.std(0, ddof=1)
    if lo is not None:
        z = np.percentile(np.max((matrix - point) / se, axis=1), 95)
        np.testing.assert_allclose(lo, point - z * se, atol=1e-15, rtol=0)
    contrasts = {
        k: {
            "mean": float(point[i]),
            "se": float(se[i]),
            "lower": None if lo is None else float(lo[i]),
        }
        for i, k in enumerate(labels)
    }
    doc = {
        "run": 3776,
        "registration": "5b14ae7c",
        "source": LOCK,
        "weights": hashes,
        "seeds": SEEDS,
        "draws": 20000,
        "trials": trials,
        "names": NAMES,
        "wins": wins,
        "vsOnlyNow": hold,
        "critical": critical,
        "positive": None if lo is None else int((lo > 0).sum()),
        "contrasts": contrasts,
        "maxError": float(max(audit)),
        "pass": wins >= 8 and all(r["pass"] for r in trials.values()),
    }
    print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    report(p.parse_args().check)
