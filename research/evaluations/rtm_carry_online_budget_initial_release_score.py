"""R4603–4616. Compare learned release with fixed limits and re-clipping."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_initial_release as train
import rtm_carry_online_budget_paired_readers as paired
import torch

fit = train.fit
dual = train.dual
ROOT = train.ROOT
score = fit.route.score
sha = dual.model.sha
METHODS = (*train.old.METHODS[:11], "R4592", "R4592Direct", "clipped", "plain")
SEEDS = tuple(range(461601, 461607))
PRIOR = ROOT / "rtm-autoresearch-4592-initial-limit-score.json"
LOCK = "69afb5f08ebd95b9eb870e387f4087e27853cac52244370176e91e900a9a2cee"


def inputs(check):
    assert sha(PRIOR) == LOCK
    saved = json.loads(PRIOR.read_text())
    _, _, (features, table, old, limits) = train.old.inputs()
    (batch, locks, x), stats = train.material()
    assert set(x) == set(features)
    for key in features:
        np.testing.assert_array_equal(x[key], features[key])
    key = dual.base.batch_key(batch)
    rows, hashes, independent = [], [], []
    with np.load(dual.fit.base.rank.PATH) as f:
        h = f["h"] / f["scale"]
    for seed in dual.train.SEEDS:
        if check:
            break
        path = train.output(seed)
        alt = train.alt("release", seed)
        hashes.append(sha(path))
        independent.append(sha(alt))
        with np.load(path) as f, np.load(alt) as g:
            assert int(f["seed"]) == int(g["seed"]) == seed
            assert str(f["input"]) == sha(dual.train.PATH)
            assert f["ordinary"].tolist() == [6, 0] and f["audit"].max() < 1e-8
            assert str(g["arm"]) == "release" and str(g["source"]) == hashes[-1]
            assert g["audit"].max() < 1e-10
            np.testing.assert_array_equal(f["batch"], key)
            np.testing.assert_array_equal(f["training"], locks)
            np.testing.assert_array_equal(f["slots"], dual.SLOTS)
            np.testing.assert_array_equal(f["order"], g["order"])
            np.testing.assert_array_equal(
                f["order"].ravel(), np.random.default_rng(seed).permutation(2560)
            )
            dual.verify(f, x["x"], h)
            raw = x["x"].reshape(-1, 2, 8)
            test = np.einsum("bi,kij,bj->bk", raw[:, 0], g["weights"], raw[:, 1])
            np.testing.assert_allclose(test, g["scores"], atol=1e-12, rtol=0)
            rows.append(np.tanh(np.concatenate([f["scores"], g["scores"][None]])))
    new = old if check else np.stack(rows)
    assert old.shape == new.shape == (5, 7, 6971, 2)
    return saved, (features, table, new, limits, old), stats, hashes, independent


def gains(panel, i, t, features, table, readers, limits, old, activity):
    n, p, q, w, y, v, *_ = panel
    a = p[t]
    run, lock = score.factor.alignment.SOURCES[i]
    src = ROOT / f"rtm-autoresearch-{run}-pool-inputs.npz"
    assert sha(src) == lock
    with np.load(src) as z:
        steps, flips = z["steps"], z["flips"]
    u = steps[:, 5] + 2
    np.testing.assert_array_equal(v, steps[:, 6])
    ab, ba = score.study.cross_predictions(i)[:, t]
    move, active, key = fit.cells(a, q[t], ab, ba, u, v)
    first = features[f"{n}_initial_index"].reshape(2, 256, 9)[t]
    valid = features[f"{n}_refresh_use"]
    np.testing.assert_array_equal(valid, v > u)
    last = first.copy()
    last[valid] = features[f"{n}_refresh_index"].reshape(2, -1, 9)[t]
    time = np.arange(64)
    late = valid[:, None, None] & (time >= v[:, None, None])
    current = np.where(late, last[..., None], first[..., None])
    age = (time - np.where(late, v[:, None, None], u[:, None, None])).clip(0)
    base = table[2 * (age + 64 * late) + (move > 0)]
    cut = np.where(active, limits[:, key], 1.0)
    result = np.zeros((len(METHODS), *a.shape))
    err = []
    checks = []
    counts = []

    eligible = []
    for reader, prior in zip(readers, old, strict=True):
        side = (move < 0).astype(int)
        z = reader[:, current, side]
        oldz = prior[:2, current, side]
        start = np.minimum(base, cut[0])
        rate = start * (1 - abs(z)) + np.maximum(z, 0)
        orig = base * (1 - abs(oldz)) + np.maximum(oldz, 0)
        plain = base * (1 - abs(z[0])) + np.maximum(z[0], 0)
        np.testing.assert_array_equal(rate[5], start)
        rates = np.concatenate(
            [
                rate,
                np.zeros_like(a)[None],
                np.ones_like(a)[None],
                orig,
                np.minimum(orig, cut[0]),
                np.minimum(rate[:1], cut[0]),
                plain[None],
            ]
        )
        assert rates.min() >= 0 and rates.max() <= 1
        pred = a + rates * move
        for k in (13, 14):
            assert not np.where(active, 0.0, pred[k] - pred[0]).any()
        assert abs(np.where(time < u[:, None, None], pred - a, 0)).max() < 1e-14
        event = (abs(pred[0] - pred[13]) > 1e-12) & (w[t, ..., None] > 0)
        possible = (abs(move) * (1 - cut[0]) > 1e-12) & (w[t, ..., None] > 0)
        assert not (event & ~possible).any()
        counts.append(event.any(1))
        eligible.append(possible.any(1))
        chk = fit.route.prior.trace.prefix.audit(np.moveaxis(pred, 0, -1), steps, flips)
        assert chk[0] > 0 and chk[1] < 1e-10
        checks.append(chk)
        original = y[:, None] - a
        direct = original**2 - (y[:, None] - pred) ** 2
        err.append(abs(direct - (2 * original - rates * move) * rates * move).max())
        result += direct / len(readers)
    assert max(err) < 2e-15
    for j, env in enumerate(("usual", "shifted")):
        changed = np.array(counts)[:, 128 * j : 128 * (j + 1)]
        label = f"{n}/{env}/{score.factor.seal.SCHEDULES[t]}"
        activity[label] = {
            "eligible": int(eligible[0][128 * j : 128 * (j + 1)].sum()),
            "bySeed": changed.sum((1, 2)).tolist(),
            "any": int(changed.any(0).sum()),
            "all": int(changed.all(0).sum()),
        }
    return result, [checks[0][0], max(e for _, e in checks), float(max(err))]


def report(check):
    saved, args, stats, hashes, independent = inputs(check)
    activity = {}

    def validate(tag, row):
        original = np.asarray(saved["rows"][tag])
        dif = abs(row[7:13] - original[[7, 8, 9, 10, 0, 1]]).max()
        if check:
            dif = max(dif, abs(row[14] - original[9]))
        return float(dif)

    result = paired.evaluate(
        METHODS, SEEDS, lambda p, i, t: gains(p, i, t, *args, activity), validate
    )
    assert len(activity) == 12
    return {
        "run": 4616,
        "registration": train.REGISTER,
        "prior": LOCK,
        "weights": hashes,
        "untied": independent,
        "training": stats,
        "released": activity,
        **result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    torch.set_num_threads(1)
    check = p.parse_args().check
    doc = report(check)
    if check:
        print("R4164 replay", doc["maxError"])
    else:
        print(json.dumps(doc, sort_keys=True, indent=2, allow_nan=False))
