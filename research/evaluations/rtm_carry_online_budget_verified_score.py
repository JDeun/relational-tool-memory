"""R4653-4664. Paired tests of rewriting three posterior coordinates after verification."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_initial_release_score as previous
import rtm_carry_online_budget_verified_write as train
import torch

dual = train.dual
sha = previous.sha
LOCK = "0b2f30d1bc736fb4dbf9ed83774f96876e672beb791e1c12327672dc091cdd40"
SOURCE = train.ROOT / "rtm-autoresearch-4616-initial-release.json"
METHODS = (
    *previous.METHODS[:9],
    "R4616",
    "R4616Direct",
    "oneState",
    "oneStateDirect",
    "request",
    "requestDirect",
)
SEEDS = tuple(range(466401, 466407))


def readers(batch, tables, hashes, locks):
    rows = []
    files = {}
    with np.load(dual.fit.base.rank.PATH) as rank:
        h = rank["h"] / rank["scale"]
    for seed in train.SEEDS:
        paths = [train.path(seed, k) for k in ("both", "untied", "replay")]
        files.update({p.name: sha(p) for p in paths})
        with np.load(paths[0]) as f, np.load(paths[1]) as g, np.load(paths[2]) as r:
            assert int(f["seed"]) == int(g["seed"]) == int(r["seed"]) == seed
            assert str(g["source"]) == str(r["source"]) == files[paths[0].name]
            assert str(f["input"]) == sha(dual.train.PATH)
            assert f["ordinary"].tolist() == r["ordinary"].tolist() == [6, 0]
            assert max(g["audit"]) < 1e-10 and max(f["audit"]) < 1e-8
            np.testing.assert_array_equal(f["batch"], dual.base.batch_key(batch))
            np.testing.assert_array_equal(f["training"], locks)
            np.testing.assert_array_equal(f["slots"], dual.SLOTS)
            np.testing.assert_array_equal(f["order"], g["order"])
            np.testing.assert_array_equal(
                f["order"].ravel(), np.random.default_rng(seed).permutation(2560)
            )
            np.testing.assert_array_equal(r["inputs"], hashes)
            dual.verify(f, tables[0], h)
            pred = np.einsum(
                "bi,kij,bj->bk", tables[0, :, :8], g["weights"], tables[0, :, 8:]
            )
            np.testing.assert_allclose(pred, g["scores"], atol=1e-12, rtol=0)
            parts = [f["scores"], g["scores"][None]]
            for j, arm in enumerate(train.ARMS[1:], 1):
                doc = train.weights(f)
                doc["scores"] = r[arm + "_scores"]
                dual.verify(doc, tables[j], h)
                assert max(r[arm + "_audit"]) < 1e-8
                parts.append(doc["scores"][:2])
            rows.append(np.tanh(np.concatenate(parts)))
    return np.stack(rows), files


def inputs(check):
    assert sha(SOURCE) == LOCK
    ref = json.loads(SOURCE.read_text())
    _, (old, table, scores, limits, _), _, weights, untied = previous.inputs(False)
    assert weights == ref["weights"] and untied == ref["untied"]
    (batch, locks, features), tables, hashes = train.material()
    if check:
        signal = np.concatenate([scores, scores[:, :2], scores[:, :2]], axis=1)
        features = old
        files = {}
    else:
        signal, files = readers(batch, tables, hashes, locks)
    return ref, (old, table, scores, limits[0], features, signal), hashes, files


def index(doc, n, t, u, v):
    first = doc[f"{n}_initial_index"].reshape(2, 256, 9)[t]
    valid = doc[f"{n}_refresh_use"]
    np.testing.assert_array_equal(valid, v > u)
    last = first.copy()
    last[valid] = doc[f"{n}_refresh_index"].reshape(2, -1, 9)[t]
    late = valid[:, None, None] & (np.arange(64) >= v[:, None, None])
    return np.where(late, last[..., None], first[..., None])


def gains(panel, i, t, old, table, scores, cap, features, signal, activity):
    n, p, q, w, y, v, *_ = panel
    a = p[t]
    run, lock = previous.score.factor.alignment.SOURCES[i]
    src = train.ROOT / f"rtm-autoresearch-{run}-pool-inputs.npz"
    assert sha(src) == lock
    with np.load(src) as f, np.load(train.state.path(i + 5)) as z:
        steps, flips = f["steps"], f["flips"]
        np.testing.assert_array_equal(steps, z["steps"])
        np.testing.assert_array_equal(flips, z["flips"])
    u = steps[:, 5] + 2
    np.testing.assert_array_equal(v, steps[:, 6])
    ab, ba = previous.score.study.cross_predictions(i)[:, t]
    move, active, key = previous.fit.cells(a, q[t], ab, ba, u, v)
    current = index(features, n, t, u, v)
    before = index(old, n, t, u, v)
    time = np.arange(64)
    late = (v > u)[:, None, None] & (time >= v[:, None, None])
    age = (time - np.where(late, v[:, None, None], u[:, None, None])).clip(0)
    base = table[2 * (age + 64 * late) + (move > 0)]
    start = np.minimum(base, np.where(active, cap[key], 1.0))
    result = np.zeros((len(METHODS), *a.shape))
    changes = []
    gaps = []
    checks = []
    errors = []
    side = (move < 0).astype(int)
    e = y[:, None] - a
    for raw, original in zip(signal, scores, strict=True):
        now = raw[:, current, side]
        prior = original[:2, before, side]
        z = np.concatenate([now[:7], prior, now[7:]])
        adjusted = start + z * np.where(z < 0, start, 1 - start)
        np.testing.assert_array_equal(adjusted[5], start)
        rates = np.concatenate(
            [adjusted[:7], np.zeros_like(a)[None], np.ones_like(a)[None], adjusted[7:]]
        )
        assert rates.min() >= 0 and rates.max() <= 1
        pred = a + move * rates
        assert abs(np.where(time < u[:, None, None], pred - a, 0)).max() < 1e-14
        check = previous.fit.route.prior.trace.prefix.audit(
            np.moveaxis(pred, 0, -1), steps, flips
        )
        assert check[0] > 0 and check[1] < 1e-10
        checks.append(check)
        gain = e**2 - (y[:, None] - pred) ** 2
        errors.append(float(abs(gain - (2 * e - rates * move) * rates * move).max()))
        result += gain / len(scores)
        diff = pred[:2] - pred[11:13]
        mask = (abs(diff) > 1e-12) & (w[t, ..., None] > 0)
        changes.append(mask.any(2))
        gaps.append(((gain[:2] - gain[11:13]) * w[t, ..., None]).sum(2))
    assert max(errors) < 2e-15
    for j, env in enumerate(("usual", "shifted")):
        sl = slice(j * 128, (j + 1) * 128)
        changed = np.stack(changes)[:, :, sl]
        delta = np.mean(gaps, axis=0)[:, sl]
        records = {}
        for k, name in enumerate(("internal", "direct")):
            any_seed = changed[:, k].any(0)
            assert np.max(np.abs(delta[k][~any_seed]), initial=0) < 3e-12
            records[name] = {
                "any": int(any_seed.sum()),
                "every": int(changed[:, k].all(0).sum()),
                "perOrder": changed[:, k].sum((1, 2)).tolist(),
                "contribution": float(np.where(any_seed, delta[k], 0).mean()),
                "conditional": float(delta[k, any_seed].mean())
                if any_seed.any()
                else None,
                "total": float(delta[k].mean()),
            }
        activity[f"{n}/{env}/{previous.score.factor.seal.SCHEDULES[t]}"] = records
    return result, [checks[0][0], max(e for _, e in checks), max(errors)]


def report(check):
    ref, args, hashes, files = inputs(check)
    activity = {}

    def validate(tag, row):
        orig = np.asarray(ref["rows"][tag])
        diff = abs(row[[5, 7, 8, 9, 10]] - orig[[5, 7, 8, 0, 1]]).max()
        if check:
            diff = max(diff, abs(row - orig[[*range(9), 0, 1, 0, 1, 0, 1]]).max())
        return float(diff)

    measured = previous.paired.evaluate(
        METHODS, SEEDS, lambda p, i, t: gains(p, i, t, *args, activity), validate
    )
    assert len(activity) == 12
    for k, v in activity.items():
        row = measured["rows"][k + "/all"]
        for i, name in enumerate(("internal", "direct")):
            assert abs(row[i] - row[11 + i] - v[name]["total"]) < 1e-15
    return {
        "run": 4664,
        "prior": LOCK,
        "inputs": hashes,
        "weights": files,
        "changed": activity,
        **measured,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    torch.set_num_threads(1)
    check = p.parse_args().check
    result = report(check)
    if check:
        print("R4616 control replay", result["maxError"])
    else:
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
