"""R4005-4020. Confirm a trust correction at the next observation without extra reads."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_both_writes as both
import rtm_carry_online_budget_centered_port_score as port
import torch

old = port.local
score = old.score
swap = old.swap
sha = port.sha
ROOT = port.ROOT
SEEDS = tuple(range(402001, 402007))
NAMES = ("confirm", "immediate", "delay", "random", "off", "directConfirm", "direct")
SECOND = ROOT / "rtm-autoresearch-4004-both-writes.json"


def signals(model, ref):
    parts = []
    for seed, lock in zip(model.dual.train.SEEDS, ref["weights"], strict=True):
        path = model.output(seed)
        assert sha(path) == lock
        with np.load(path) as f:
            parts.append(np.tanh(f["scores"][swap.IDS]))
    x = np.stack(parts)
    assert x.shape == (5, 3, 6971, 2) and not x[:, 2].any()
    return x


def evaluate(panel, i, t, features, raw, table):
    n, p, q, w, y, v, *_ = panel
    num, lock = score.factor.alignment.SOURCES[i]
    path = ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
    assert sha(path) == lock
    with np.load(path) as f:
        u = f["steps"][:, 5] + 2
    use = v > u
    np.testing.assert_array_equal(features[f"{n}_refresh_use"], use)
    sig = swap.signals(features, n, t, raw)[:, :2]
    # Both direction slots are cached at receipt, before observing a refresh.
    first, second = sig[:, :, 0], sig[:, :, 1]
    agree = (first * second > 0) & use[None, None, :, None, None]
    ab = score.study.cross_predictions(i)[0, t]
    d0 = ab + 0.8 * (q[t] - ab) - p[t]
    h, r, k = np.where((d0 != 0) & (w[t, :, :, None] > 0))
    late = use[h] & (k >= v[h])
    age = k - np.where(late, v[h], u[h])
    assert age.min() >= 0
    d = d0[h, r, k]
    slot = (d < 0).astype(int)
    base = table[2 * (age + 64 * late) + (d > 0)]
    e = y[h, k] - p[t, h, r, k]
    now = sig[:, :, late.astype(int), h, r, slot]
    allow = agree[:, :, h, r, slot] & late
    assert not allow[:, :, ~late].any()
    off = e**2 - (e - base * d) ** 2
    beta = base + now * np.where(now < 0, base, 1 - base)
    gained = e**2 - (e - beta * d) ** 2
    extra = (gained - off) * late
    accepted = off + extra * allow
    applied = now * allow
    check = base * (1 - abs(applied)) + np.maximum(0, applied)
    err = float(np.max(abs(accepted - (2 * e * check * d - (check * d) ** 2))))
    assert err < 2e-15
    np.testing.assert_array_equal(
        accepted[:, :, ~late], np.broadcast_to(off[~late], accepted[:, :, ~late].shape)
    )
    # Exposure probability within each 32-history block, conditioning on refresh.
    mask = agree[:, 0].transpose(1, 2, 0, 3)
    exposure = np.zeros_like(mask, dtype=float)
    for a in range(0, 256, 32):
        ids = a + np.flatnonzero(use[a : a + 32])
        if not len(ids):
            continue
        exposure[ids] = mask[ids].mean(0)
        rotations = sum(
            np.roll(mask[ids].astype(int), j, axis=0) for j in range(len(ids))
        )
        np.testing.assert_array_equal(exposure[ids], rotations / len(ids))
    chance = exposure[h, r, :, slot].T
    random = off + (extra[:, 0] * chance).mean(0)
    values = np.stack(
        [
            accepted[:, 0].mean(0),
            gained[:, 0].mean(0),
            off + extra[:, 0].mean(0),
            random,
            off,
            accepted[:, 1].mean(0),
            gained[:, 1].mean(0),
        ]
    )
    gains = np.zeros((7, 256, 9, 64))
    gains[:, h, r, k] = values
    # Per-path sums suffice to recompute the random control after deleting a donor.
    unit = np.zeros_like(exposure)
    np.add.at(unit, (h, r, slice(None), slot), extra[:, 0].T / (5 * 64))
    np.testing.assert_allclose(
        (unit * exposure).sum((-1, -2)),
        (gains[3] - gains[4]).mean(-1),
        rtol=0,
        atol=1e-15,
    )
    stats = {}
    for j, env in enumerate(("usual", "shifted")):
        pop = (h // 128 == j) & late
        weight = w[t, h[pop], r[pop]]
        assert weight.sum() > 0
        stats[env] = {
            "refresh": int(use[j * 128 : (j + 1) * 128].sum()),
            "trigger": np.average(allow[:, :, pop], axis=-1, weights=weight)
            .mean(0)
            .tolist(),
            "random": float(np.average(chance[:, pop], axis=-1, weights=weight).mean()),
        }
    return gains, mask, unit, use, stats, err


def pseudo(errors, weights, gain, mask, unit, use):
    diff = gain[:1] - gain[1:]
    original = score.study.joint.group(errors, diff, weights).T
    np.testing.assert_allclose(
        original, score.prior.audit.pairs(errors, diff), atol=1e-14, rtol=0
    )
    # For random acceptance, deleting a history also changes the donor pool.
    w = score.study.joint.data.a.W
    delta = errors[:, None, :, None] - errors[None, :, None, :]
    pair = ((1 + np.sign(delta)) / 2 @ w) * w
    pair[np.arange(32), np.arange(32)] = 0
    np.testing.assert_allclose(pair.sum(1) / 31, weights, atol=1e-15, rtol=0)
    point = (diff[2] * weights).sum() / 32
    updated = []
    for drop in range(32):
        keep = np.arange(32) != drop
        marginal = pair[:, keep].sum(1)[keep] / 30
        donors = use & keep
        chance = mask[donors].mean(0) if donors.any() else np.zeros_like(unit[0])
        rand = gain[4] + (unit * chance).sum((-1, -2))
        leave = ((gain[0] - rand)[keep] * marginal).sum() / 31
        updated.append(32 * point - 31 * leave)
    original[:, 2] = np.array(updated) - np.mean(updated) + point
    np.testing.assert_allclose(
        original.mean(0), (diff * weights).sum((1, 2)) / 32, rtol=0, atol=1e-15
    )
    return original


def family(model, ref, features, external, errdata):
    raw = signals(model, ref)
    table = np.array(external["development"]["direction"]["beta"])
    labels = []
    draws = []
    means_by_column = []
    rows = {}
    stats = {}
    errors = []
    guards = []
    checks = []
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == score.factor.RUNS[i]
        cached = []
        for t, schedule in enumerate(score.factor.seal.SCHEDULES):
            gain, mask, unit, use, counts, err = evaluate(
                panel, i, t, features, raw, table
            )
            errors.append(err)
            cached.append((gain.mean(-1), mask, unit, use))
            obs = (gain * panel[3][t, None, :, :, None]).sum(2)
            for j, env in enumerate(("usual", "shifted")):
                stats[f"{n}/{env}/{schedule}"] = counts[env]
                for part, flag in meta[2].items():
                    key = f"{env}/{schedule}/{part}"
                    subset = flag & (np.arange(256)[:, None] // 128 == j)
                    row = obs[:, subset].mean(1)
                    target = np.array(ref["trials"][str(n)]["rows"][key])
                    errors.append(abs(row[[1, 6, 4]] - target[[0, 1, 5]]).max())
                    rows[f"{n}/{key}"] = row
        for j, env in enumerate(("usual", "shifted")):
            columns = []
            for t, schedule in enumerate(score.factor.seal.SCHEDULES):
                gain, mask, unit, use = cached[t]
                blocks = []
                key = f"{n}/{env}/{schedule}/all"
                for start in range(j * 128, (j + 1) * 128, 32):
                    sl = slice(start, start + 32)
                    blocks.append(
                        pseudo(
                            errdata[i, t, sl],
                            panel[3][t, sl],
                            gain[:, sl],
                            mask[sl],
                            unit[sl],
                            use[sl],
                        )
                    )
                b = np.concatenate(blocks)
                errors.append(abs(b.mean(0) - (rows[key][0] - rows[key][1:])).max())
                means_by_column.extend(b.mean(0))
                columns.append(b)
                labels.extend(f"{ref['run']}/{key}/{name}" for name in NAMES[1:])
            ns = np.random.default_rng(SEEDS[2 * i + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            draws.append(ns.reshape(20000, 128) @ np.column_stack(columns) / 128)
        full, protected = [
            np.stack(
                [
                    v
                    for k, v in rows.items()
                    if k.startswith(f"{n}/") and k.endswith("/all") == state
                ]
            )
            for state in (True, False)
        ]
        assert full.shape == (4, 7) and protected.shape == (20, 7)
        harm = (protected < 0).sum(0)
        guards.append(harm.tolist())
        checks.append(
            bool(
                harm[0] <= harm[4]
                and full[:, 0].mean() * 1e6 >= external["developmentTargets"][i]
            )
        )
    assert len(rows) == 72 and max(errors) < 2e-15
    checks.extend(
        bool(rows[f"3456/shifted/{s}/change"][0] >= 0)
        for s in score.factor.seal.SCHEDULES
    )
    full = np.stack([v for k, v in rows.items() if k.endswith("/all")])
    means = full.reshape(3, 4, 7).mean(1)
    wins = (full[:, :1] > full[:, 1:]).sum(0)
    # Columns iterate environments before schedules. Rows were inserted in the reverse order.
    point = np.array(means_by_column)
    for label, value in zip(labels, point, strict=True):
        _, rest = label.split("/", 1)
        tag, name = rest.rsplit("/", 1)
        expected = rows[tag][0] - rows[tag][NAMES.index(name)]
        np.testing.assert_allclose(value, expected, atol=1e-15, rtol=0)
    info = {
        "source": ref["run"],
        "weights": ref["weights"],
        "stats": stats,
        "means": means.tolist(),
        "wins": wins.tolist(),
        "losses": guards,
        "checks": checks,
        "maxError": float(max(errors)),
        "rows": {k: v.tolist() for k, v in rows.items()},
        "eligible": bool(
            all(checks) and (wins >= 8).all() and (means[:, :1] > means[:, 1:]).all()
        ),
    }
    return info, labels, point, np.column_stack(draws)


def report(check):
    assert sha(port.SOURCE) == port.LOCK and sha(old.TABLE) == old.TABLE_LOCK
    first = json.loads(port.SOURCE.read_text())
    with np.load(both.dual.train.PATH) as f:
        features = {k: f[k] for k in f.files if k.endswith(("_index", "_use"))}
    external = json.loads(old.TABLE.read_text())
    errdata = score.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(score.prior.reader.PATH) as f:
        errors = np.concatenate([errdata, f["grid"][None, ..., 5, 0]])
    a = family(both.prior, first, features, external, errors)
    if check:
        print("R3944 replay", a[0]["maxError"])
        return
    latest = json.loads(SECOND.read_text())
    assert latest["run"] == 4004 and latest["centered"] == port.LOCK
    b = family(both, latest, features, external, errors)
    point = np.concatenate([a[2], b[2]])
    matrix = np.column_stack([a[3], b[3]])
    labels = a[1] + b[1]
    assert len(set(labels)) == 144 and matrix.shape == (20000, 144)
    critical, lo = score.study.joint.simultaneous.simultaneous(point, matrix)
    se = matrix.std(0, ddof=1)
    if lo is not None:
        manual = np.percentile(np.max((matrix - point) / se, axis=1), 95)
        np.testing.assert_allclose(lo, point - manual * se, atol=1e-15, rtol=0)
    details = {}
    for i, entry in enumerate((a, b)):
        doc = entry[0]
        counts = (
            (lo.reshape(2, 12, 6)[i] > 0).sum(0) if lo is not None else np.zeros(6, int)
        )
        doc["positive"] = counts.tolist()
        doc["pass"] = doc["eligible"] and bool((counts[[2, 3, 4]] > 0).all())
        details[str(doc["source"])] = doc
    contrasts = {
        k: {
            "mean": float(point[i]),
            "se": float(se[i]),
            "lower": None if lo is None else float(lo[i]),
        }
        for i, k in enumerate(labels)
    }
    result = {
        "run": 4020,
        "registration": "c051c229",
        "sources": [port.LOCK, sha(SECOND)],
        "names": NAMES,
        "seeds": SEEDS,
        "draws": 20000,
        "critical": critical,
        "families": details,
        "contrasts": contrasts,
    }
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    report(p.parse_args().check)
