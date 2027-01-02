"""R4193-4200. Paired factorial effects of changing the inactive and active rewards."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_reward_factor_score as paired
import torch

factor = paired.factor
old = paired.exposure.old
base = old.base
score = old.score
sha = old.swap.sha
ROOT = factor.exposure.cross.ROOT
ARMS = ("00", "10", "01", "11")
SOURCES = (
    "3944-centered-score",
    "4184-factor-10",
    "4192-factor-01",
    "4164-exposure-score",
)
COMPARISONS = ("internal", "direct", "difference")
TERMS = ("removeInactive", "changeActive", "interaction")
SEEDS = tuple(range(420001, 420007))
COEFF = np.array(
    [[-0.5, 0.5, -0.5, 0.5], [-0.5, -0.5, 0.5, 0.5], [1.0, -1.0, -1.0, 1.0]]
)


def effects(x):
    # Last two axes are arm and method. The paired contrast is taken before sampling.
    assert x.shape[-2:] == (4, 2)
    a, b, c, d = np.moveaxis(x, -2, 0)
    raw = np.stack(
        [((b - a) + (d - c)) / 2, ((c - a) + (d - b)) / 2, (d - c) - (b - a)], -1
    )
    np.testing.assert_allclose(raw[..., 0] + raw[..., 1], d - a, atol=1e-15, rtol=0)
    out = np.concatenate([raw, raw[..., :1, :] - raw[..., 1:, :]], -2)
    full = np.concatenate([x, x[..., :1] - x[..., 1:]], -1)
    np.testing.assert_allclose(
        out, np.swapaxes(full, -1, -2) @ COEFF.T, atol=1e-15, rtol=0
    )
    return out


def sources(check):
    candidates = [
        factor.exposure.prior,
        factor.candidate("10"),
        factor.candidate("01"),
        factor.exposure,
    ]
    entries = []
    hashes = {}
    keys = []
    features = None
    for arm, name, candidate in zip(ARMS, SOURCES, candidates, strict=True):
        batch, locks, features = candidate.prepare()
        key = factor.dual.base.batch_key(batch)
        keys.append(key)
        if check and arm != "00":
            continue
        src = ROOT / f"rtm-autoresearch-{name}.json"
        record = json.loads(src.read_text())
        assert record["run"] == int(name[:4]) and record["names"][:2] == [
            "internal",
            "direct",
        ]
        if arm == "00":
            assert sha(src) == paired.exposure.prior.LOCK
        elif arm in factor.ARMS:
            assert record["arm"] == arm and record["registration"] == factor.REGISTER
        else:
            assert record["registration"] == "e54354a9"
        rows = []
        for seed, lock in zip(
            candidate.dual.train.SEEDS, record["weights"], strict=True
        ):
            path = candidate.output(seed)
            assert sha(path) == lock
            with np.load(path) as z:
                np.testing.assert_array_equal(z["batch"], key)
                np.testing.assert_array_equal(z["training"], locks)
                np.testing.assert_array_equal(z["slots"], candidate.dual.SLOTS)
                np.testing.assert_array_equal(
                    z["order"].ravel(), np.random.default_rng(seed).permutation(2560)
                )
                assert z["ordinary"].tolist() == [6, 0] and z["audit"].max() < 1e-8
                rows.append(np.tanh(z["scores"][:2]))
        hashes[arm] = sha(src)
        entries.append((record, np.stack(rows)))
    assert len({k[2] for k in keys}) == 4
    for k in (0, 1, 3):
        assert len({z[k] for z in keys}) == 1
    if check:
        # Nonidentical numerical fixtures for the contrast axes, not experiments.
        orig = entries[0][1]
        entries.extend((None, x) for x in (orig * 0.8, -orig, orig * 0.25))
    refs, signal = zip(*entries, strict=True)
    return features, refs, np.stack(signal), hashes


def gains(panel, i, t, signals, features, table):
    n, p, q, w, y, v, *_ = panel
    run, lock = score.factor.alignment.SOURCES[i]
    source = ROOT / f"rtm-autoresearch-{run}-pool-inputs.npz"
    assert sha(source) == lock
    with np.load(source) as z:
        u = z["steps"][:, 5] + 2
    ab = score.study.cross_predictions(i)[0, t]
    move = ab + 0.8 * (q[t] - ab) - p[t]
    h, r, k = np.where((move != 0) & (w[t, :, :, None] > 0))
    first = features[f"{n}_initial_index"].reshape(2, 256, 9)[t]
    valid = features[f"{n}_refresh_use"]
    np.testing.assert_array_equal(valid, v > u)
    last = first.copy()
    last[valid] = features[f"{n}_refresh_index"].reshape(2, -1, 9)[t]
    late = valid[h] & (k >= v[h])
    index = np.where(late, last[h, r], first[h, r])
    age = k - np.where(late, v[h], u[h])
    assert age.min() >= 0
    d = move[h, r, k]
    s = signals[:, :, :, index, (d < 0).astype(int)]
    rate = table[2 * (64 * late + age) + (d > 0)] * (1 - abs(s)) + np.maximum(s, 0)
    assert rate.min() >= 0 and rate.max() <= 1
    e = y[h, k] - p[t, h, r, k]
    raw = (e**2 - (e - d * rate) ** 2).mean(1)
    np.testing.assert_allclose(
        raw, 2 * e * d * rate.mean(1) - d * d * (rate**2).mean(1), atol=2e-15, rtol=0
    )
    values = np.zeros((4, 2, 256, 9, 64))
    values[:, :, h, r, k] = raw
    return values


def report(check):
    features, refs, signals, hashes = sources(check)
    assert sha(old.TABLE) == old.TABLE_LOCK
    table = np.array(
        json.loads(old.TABLE.read_text())["development"]["direction"]["beta"]
    )
    errors = score.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(score.prior.reader.PATH) as f:
        errors = np.concatenate([errors, f["grid"][None, ..., 5, 0]])
    samples, points, names, audit = [], [], [], []
    rows = {}
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == score.factor.RUNS[i]
        w = panel[3]
        blocks = [[], []]
        for t, s in enumerate(score.factor.seal.SCHEDULES):
            g = gains(panel, i, t, signals, features, table)
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(j * 128, j * 128 + 128)
                value = (g[:, :, sl] * w[t, sl, :, None]).sum(-2)
                for part, flag in meta[2].items():
                    key = f"{env}/{s}/{part}"
                    avg = value[:, :, flag[sl]].mean(-1)
                    for a, ref in enumerate(refs):
                        if ref is not None:
                            target = ref["trials"][str(n)]["rows"][key][:2]
                            audit.append(float(abs(avg[a] - target).max()))
                    rows[f"{n}/{key}"] = {
                        "gain": avg.tolist(),
                        "effects": effects(avg).tolist(),
                    }
                jack = []
                for h in range(sl.start, sl.stop, 32):
                    b = slice(h, h + 32)
                    raw = g[:, :, b].mean(-1).reshape(8, 32, 9)
                    err = errors[i, t, b]
                    one = score.study.joint.group(err, raw, w[t, b]).T
                    two = score.prior.audit.pairs(err, raw)
                    np.testing.assert_allclose(one, two, rtol=0, atol=2e-14)
                    jack.append(effects(one.reshape(32, 4, 2)).reshape(32, 9))
                pseudo = np.concatenate(jack)
                target = np.array(rows[f"{n}/{env}/{s}/all"]["effects"]).ravel()
                audit.append(float(abs(pseudo.mean(0) - target).max()))
                blocks[j].append(pseudo)
        for j, env in enumerate(("usual", "shifted")):
            matrix = np.column_stack(blocks[j])
            count = np.random.default_rng(SEEDS[2 * i + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            draws = count.reshape(20000, 128) @ matrix / 128
            check_draws = (
                sum(count[:, b] @ x for b, x in enumerate(np.split(matrix, 4))) / 128
            )
            np.testing.assert_allclose(draws, check_draws, atol=1e-15, rtol=0)
            samples.append(draws)
            points.extend(matrix.mean(0))
            names.extend(
                f"{n}/{env}/{s}/{m}/{k}"
                for s in score.factor.seal.SCHEDULES
                for m in COMPARISONS
                for k in TERMS
            )
    assert max(audit) < 2e-15 and len(rows) == 72 and len(set(names)) == 108
    data = np.column_stack(samples)
    point = np.array(points)
    assert data.shape == (20000, 108)
    se = data.std(0, ddof=1)
    q = None
    if (se > 0).all():
        q = float(np.percentile(abs((data - point) / se).max(1), 95))
    tests = {}
    for i, key in enumerate(names):
        n, env, s, m, k = key.split("/")
        ref = rows[f"{n}/{env}/{s}/all"]["effects"][COMPARISONS.index(m)][
            TERMS.index(k)
        ]
        assert abs(ref - point[i]) < 2e-15
        tests[key] = {
            "mean": float(point[i]),
            "se": float(se[i]),
            "lower": None if q is None else float(point[i] - q * se[i]),
            "upper": None if q is None else float(point[i] + q * se[i]),
        }
    summary = {}
    for m in COMPARISONS:
        for k in TERMS:
            items = [v for key, v in tests.items() if key.endswith(f"/{m}/{k}")]
            assert len(items) == 12
            summary[f"{m}/{k}"] = {
                "above": sum(x["mean"] > 0 for x in items),
                "positive": sum(
                    x["lower"] is not None and x["lower"] > 0 for x in items
                ),
                "negative": sum(
                    x["upper"] is not None and x["upper"] < 0 for x in items
                ),
            }
    return {
        "run": 4200,
        "registration": factor.REGISTER,
        "arms": ARMS,
        "methods": COMPARISONS,
        "terms": TERMS,
        "sources": hashes,
        "seeds": SEEDS,
        "draws": 20000,
        "critical": q,
        "rows": rows,
        "tests": tests,
        "summary": summary,
        "maxError": max(audit),
        "consistent": [
            k for k in TERMS[:2] if summary[f"difference/{k}"]["positive"] == 12
        ],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    result = report(check)
    if check:
        print("R3944 and contrast fixtures", len(result["tests"]), result["maxError"])
    else:
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
