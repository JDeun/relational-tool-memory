"""R5280. Learn when to attenuate a verification from past paired tool outcomes."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_binding_transfer as transfer
import rtm_carry_online_budget_cause_repair_score as repair
import rtm_carry_online_budget_cause_residual as residual
import torch

from research.runtime.rtm_paired_trust import PairedTrust, summary

inc = repair.inc
f = inc.f
ARMS = tuple(f.CANDIDATES[j] for j in repair.MODELS)
ENVS = inc.s.ENVS
REG = "aa9fde05ab69fd67c04e69d512b5cafddae6b740"
NAMES = ("internal", "direct", "refit", "off", "rotated", "first", "odds", "F")
SEEDS = (528001, 528002)
DRAWS = 20000


def relation(reads, initial, current, turn=0):
    a = np.tanh(reads)
    c = np.roll(a - a.mean(0), -turn, axis=0).transpose(1, 0, 2).reshape(a.shape[1], 6)
    return np.column_stack((c[initial], c[current]))


def observations(doc, t, prob, values, rows):
    steps = doc["steps"]
    p = doc["one"][t]
    start = steps[:, 5] + 2
    use = np.broadcast_to(np.arange(64) >= start[:, None, None], p.shape)
    h, b, k = ix = np.where(use)
    due = start[h]
    middle, late = inc.phases(steps)
    fresh = late[h, 0, k]
    phase = middle[h, 0, k].astype(int) + 2 * fresh
    now = np.where(fresh, steps[h, 6], due)
    assert (now <= k).all()
    initial = doc["indices"][0, t, h, b]
    current = doc["indices"][fresh.astype(int), t, h, b]
    hit = (doc["flips"][h, b] & 32) != 0
    before, after = [
        np.where(hit, prob[h, b, j], 1 - prob[h, b, j]) for j in (due, now)
    ]
    assert 0 < after.min() <= after.max() < 1
    q, ab = [doc[name][t][ix] for name in ("two", "ab")]
    fixed = ab + 0.8 * (q - ab)
    delta = np.minimum(1, (1 - after) / after) * (fixed - p[ix])
    fast = values[1, 1, t][ix] - values[1, 0, t][ix]
    shared = np.column_stack(
        (
            np.ones(len(k)),
            np.eye(3)[phase],
            k - due,
            hit,
            before,
            after,
            p[ix],
            delta,
            fast,
            rows[initial].reshape(len(h), 16),
            rows[current].reshape(len(h), 16),
        )
    )
    assert shared.shape == (len(k), 43) and np.isfinite(shared).all()
    return ix, initial, current, shared, delta, fixed


def load(train):
    src = repair.archive if train else inc.trial
    file = f.ROOT / (
        "rtm-autoresearch-5124-wait-trial.json"
        if train
        else "rtm-autoresearch-5264-variance-trial.json"
    )
    ref = json.loads(file.read_text())
    entries, key, docs = src.seal.load()
    assert key == ref["seal"]
    with src.trial_context():
        head, files, labels = src.prior.outcomes(entries, key)
    assert (
        head == ref["publication"]
        and {str(k): v for k, v in files.items()} == ref["sources"]
    )
    return src, docs, labels, ref, f.pred.sha(file)


def panels(train, source):
    src, docs, labels, _, _ = source
    with np.load(repair.run.PATH if train else transfer.QWEN) as archive:
        for i, (doc, lab) in enumerate(zip(docs, labels, strict=True)):
            if train:
                repair.run.check(i, archive)
                reads = archive[f"panel{i}"]
            else:
                reads = transfer.validate_qwen(i, archive)
            rows = archive[f"writes{i}"][0]
            with patch.object(f, "value", src.forecast.value):
                prob, _ = f.inputs(i, doc)
            values = src.forecast.duration.verify(i)
            print("fit" if train else "test", i, file=sys.stderr, flush=True)
            for t, name in enumerate(f.SCHEDULES):
                obs = observations(doc, t, prob[t], values, rows)
                yield i, t, name, doc, lab, reads, obs


def keys():
    return [(j, k, m) for j in range(2) for k in range(5) for m in range(2)]


def fit(source):
    moment = {}
    for _, t, _, doc, (y, _), reads, obs in panels(True, source):
        ix, initial, current, shared, delta, _ = obs
        h, b, k = ix
        args = doc["one"][t][ix], delta, y[h, k], doc["prob"][t, h, b]
        for key in [None, *keys()]:
            x = shared
            if key is not None:
                rel = relation(reads[(slice(None), *key)], initial, current)
                x = np.column_stack((shared, rel))
            g, r = summary(x, *args)
            if key not in moment:
                moment[key] = g, r
            else:
                moment[key][0][:] += g
                moment[key][1][:] += r
    return {k: PairedTrust(*v) for k, v in moment.items()}


def evaluate(model, x, p, d):
    out = model(*map(torch.from_numpy, (x, p, d))).numpy()
    assert out.min() >= -1e-12 and out.max() <= 1 + 1e-12
    return out


def predictions(models, one, reads, obs):
    ix, initial, current, shared, delta, fixed = obs
    p = one[ix]
    common = evaluate(models[None], shared, p, delta)
    off = np.column_stack((shared, np.zeros((len(p), 12))))
    for j in range(2):
        for seed in range(5):
            stack = np.broadcast_to(one, (8, *one.shape)).copy()
            for m in range(2):
                key = j, seed, m
                signals = reads[(slice(None), *key)]
                rel = relation(signals, initial, current)
                stack[m][ix] = evaluate(
                    models[key], np.column_stack((shared, rel)), p, delta
                )
                if not m:
                    alt = relation(signals, initial, current, 1)
                    stack[3][ix] = evaluate(models[key], off, p, delta)
                    stack[4][ix] = evaluate(
                        models[key], np.column_stack((shared, alt)), p, delta
                    )
            stack[2][ix] = common
            stack[6][ix] = p + delta
            stack[7][ix] = fixed
            yield j, seed, stack


def compare(models, source):
    rows = [{} for _ in range(4)]
    jack = np.empty((4, 2, 128, 2, 2, 7))
    hashes = []
    for i, t, name, doc, (y, masks), reads, obs in panels(False, source):
        one = doc["one"][t]
        w = doc["prob"][t]
        gain = np.zeros((2, len(NAMES), *one.shape))
        for j, seed, pred in predictions(models, one, reads, obs):
            hashes.append(f.raw.digest(pred))
            gain[j] += ((y[:, None] - one) ** 2 - (y[:, None] - pred) ** 2) / 5
        assert not gain[:, 5].any()
        for e, env in enumerate(ENVS):
            sl = slice(128 * e, 128 * (e + 1))
            total = (gain[:, :, sl] * w[sl, :, None]).sum(-2)
            for part, mask in masks.items():
                rows[i][f"{env}/{name}/{part}"] = total[:, :, mask[sl]].mean(-1)
            for h in range(0, 128, 32):
                block = slice(e * 128 + h, e * 128 + h + 32)
                avg = gain[:, :, block].mean(-1)
                diff = (avg[:, :1] - avg[:, 1:]).reshape(14, 32, 9)
                err = doc["error"][t, block]
                pseudo = inc.s.score.joint.group(err, diff, w[block]).T
                np.testing.assert_allclose(
                    pseudo, inc.s.score.checks.pairs(err, diff), atol=2e-14, rtol=0
                )
                jack[i, e, h : h + 32, t] = pseudo.reshape(32, 2, 7)
    assert len(hashes) == 80 and all(len(row) == 24 for row in rows)
    return {k: np.mean([row[k] for row in rows], axis=0) for k in rows[0]}, jack, hashes


def summarize(avg, jack, ref):
    with patch.object(residual, "SEEDS", SEEDS):
        mu, se, valid, c = residual.bands(jack)
    allkeys = [f"{e}/{t}/all" for e in ENVS for t in f.SCHEDULES]
    assert mu.shape == (5, 2, 7) and len(avg) == 24
    out = {}
    decisions = {}
    for j, arm in enumerate(ARMS):
        for i, k in enumerate([*allkeys, "pooled"]):
            if i < 4:
                np.testing.assert_allclose(
                    mu[i, j], avg[k][j, 0] - avg[k][j, 1:], atol=1e-14, rtol=0
                )
            out.setdefault(k, {})[arm] = {
                m: {
                    "estimate": float(u),
                    "lo": float(u - c * v) if ok else None,
                    "hi": float(u + c * v) if ok else None,
                }
                for m, u, v, ok in zip(
                    NAMES[1:], mu[i, j], se[i, j], valid[i, j], strict=True
                )
            }
        for k, col in avg.items():
            for m in ("odds", "F", "first"):
                expected = ref["means"][k]["means"][repair.MODELS[j]][
                    ref["methods"].index(m)
                ]
                assert abs(col[j, NAMES.index(m)] - expected) < 1e-13
        lost = [k for k, v in avg.items() if k not in allkeys and v[j, 0] < -1e-14]
        bounds = int((valid[:4, j] & (mu[:4, j] > c * se[:4, j])).sum())
        decisions[arm] = {
            "pass": bounds == 28 and not lost,
            "bounds": bounds,
            "losses": lost,
        }
    return {
        "results": out,
        "critical": c,
        "decisions": decisions,
        "valid": int(valid.sum()),
    }


def report():
    old = load(True)
    models = fit(old)
    weights = {str(k): m.coefficient.tolist() for k, m in models.items()}
    train = old[-1]
    del old
    new = load(False)
    avg, jack, hashes = compare(models, new)
    return {
        "run": 5280,
        "registration": REG,
        "exploratory": True,
        "methods": NAMES,
        "training": train,
        "test": new[-1],
        "reads": [f.pred.sha(path) for path in (repair.run.PATH, transfer.QWEN)],
        "draws": DRAWS,
        "seeds": SEEDS,
        "weights": weights,
        "predictions": hashes,
        "means": {k: v.tolist() for k, v in avg.items()},
        "jack": jack.tolist(),
        **summarize(avg, jack, new[3]),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
