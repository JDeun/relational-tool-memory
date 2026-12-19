"""R3155–3162. Nested sign agreement before using verified memories."""

import json
import sys
from itertools import combinations

import numpy as np
import rtm_carry_online_current_increment_signed_score as last
import torch

signed, fit, score = last.signed, last.fit, last.score
prev, frozen, folds = signed.prev, signed.frozen, signed.folds
RESULT = last.SOURCE.with_name("rtm-autoresearch-3154-signed-score.json")
MODES = ("single", "average", "agree", "minimum")
EPS = 1e-12


def materials(lock):
    sha = fit.trial.seal.sha

    def checked(path, digest):
        assert sha(path) == digest
        return json.loads(path.read_text())

    held = checked(RESULT, lock)
    ref = checked(last.SOURCE, held["source"])
    saved = checked(
        score.SOURCE,
        checked(folds.SOURCE, checked(signed.SOURCE, ref["source"])["source"])[
            "source"
        ],
    )
    docs = frozen.weights()
    raw, _ = frozen.refit.port.signals(saved["ports"])
    data, features = frozen.first.prior.materials()
    blocks, panels = zip(
        *(
            signed.prepare(n, i, data[i], features[i], raw, docs, saved)
            for i, n in enumerate(prev.TRIALS)
        ),
        strict=True,
    )
    return blocks, panels, docs, ref, held


def transfer(old):
    _, doc, y, masks, steps, flips = fit.train.b.delay.load(old)
    d, j, _, _, live, u, idx = frozen.evidence.load()
    _, raw, local = frozen.readouts(u, doc["locks"])
    h, path = np.indices(flips.shape)
    entries = []
    for t, stop in enumerate(doc["stop"]):
        choice = j[h, path, stop]
        np.testing.assert_array_equal(choice, doc["choices"][t])
        neutral = idx[h, path, stop, 1]
        assert not u[neutral][..., 1, 4].any()
        z = fit.signal(raw[neutral], local[neutral])
        x, on = fit.design(steps, stop, flips, choice, d["base"], d["verified"])
        np.testing.assert_array_equal(on, live[h, path, stop])
        p = doc["forecast"][t, fit.trial.NAMES.index("noExtra")]
        entries.append((x, z, p, d["verified"][h, path, choice], on))
    return entries, d["base"], y, [masks[k] for k in prev.bounds.PHASES], steps, flips


def training(blocks):
    models = {}
    for k in (3, 4, 5):
        for ids in combinations(range(5), k):
            pairs = [v for i in ids for v in blocks[i]]
            theta, error = fit.solve(
                *(np.sum(items, 0) for items in zip(*pairs, strict=True))
            )
            models[ids] = (theta, error)
    return models


def select(models, held):
    ids = tuple(i for i in range(5) if i != held)
    subsets = list(combinations(ids, len(ids) - 1))
    assert len(set(subsets)) == len(ids) and all(held not in s for s in subsets)
    return models[ids][0], [models[s][0] for s in subsets], subsets


def raw_update(x, z, theta):
    coeff = np.einsum("hpmk,mkj->hpmj", z, theta)
    off = np.broadcast_to(theta[:4, 0, :], (*z.shape[:2], 4, 10))
    return np.einsum(
        "hpmj,hptj->mhpt",
        np.concatenate([coeff, off, np.zeros_like(off[:, :, :1])], axis=2),
        x,
    )


def combine(updates, p, b, f):
    lo, hi = np.minimum(b, f), np.maximum(b, f)
    count = 0
    for u in updates:
        assert np.isfinite(u).all()
        candidate = np.where(u == 0, p, np.clip(p + u * (f - b), lo, hi))
        if count == 0:
            plus = u > EPS
            minus = u < -EPS
            total = candidate.copy()
            closest = candidate
        else:
            plus &= u > EPS
            minus &= u < -EPS
            total += candidate
            closest = np.where(
                abs(candidate - p) < abs(closest - p), candidate, closest
            )
        count += 1
    assert count >= 2
    ok = plus | minus
    avg = total / count
    return (avg, np.where(ok, avg, p), np.where(ok, closest, p)), ok


def summarize(gain, masks, schedule, out):
    for i, env in enumerate(("usual", "shifted")):
        s = slice(128 * i, 128 * (i + 1))
        for label, mask in zip(prev.bounds.PHASES, masks, strict=True):
            out[f"{env}/{schedule}/{label}"] = (
                int(mask[s].sum()),
                gain[:, s][:, mask[s]].mean(1),
            )


def evaluate(panel, theta, ensemble):
    entries, b, y, masks, steps, flips = panel
    tables = {k: {} for k in MODES}
    checks = []
    rates = {}
    for schedule, (x, z, p, f, live) in zip(frozen.SCHEDULES, entries, strict=True):
        single = signed.outputs(x, z, theta, p, b, f, live)[0]
        decisions, ok = combine((raw_update(x, z, t) for t in ensemble), p, b, f)
        valid = live & (abs(f - b) > EPS)
        counts = np.einsum("mhpt,p->m", ok & valid, fit.trial.W)
        mass = np.einsum("hpt,p->", valid.astype(float), fit.trial.W)
        rates[schedule] = {"mass": float(mass), "agree": counts.tolist()}
        for mode, pred in zip(MODES, (single, *decisions), strict=True):
            # Averaging unchanged predictions may introduce rounding noise.
            pred = np.where(live, pred, p)
            pred[-1] = p
            assert pred.min() >= -1e-12 and pred.max() <= 1 + 1e-12
            n, err = fit.train.b.delay.prefix.audit(
                np.moveaxis(pred, 0, -1), steps, flips
            )
            assert n > 0 and err < 1e-10
            checks.append(err)
            gain = np.average(
                (b - y[:, None, :]) ** 2 - (pred - y[:, None, :]) ** 2,
                axis=2,
                weights=fit.trial.W,
            )
            summarize(gain, masks, schedule, tables[mode])
    return tables, max(checks), rates


def summary(parts, ref, docs=None):
    result = {}
    for mode in MODES:
        if docs is None:
            rows = {
                k: dict(zip(score.NAMES, v.tolist(), strict=True))
                for k, (_, v) in parts[0][mode].items()
            }
            details = {}
        else:
            rows, details, _ = folds.aggregate([p[mode] for p in parts], docs)
        result[mode] = {
            "rows": rows,
            "details": details,
            "decisions": score.compare(rows),
        }
    original = ref["results"]["both"]
    for tag, row in original["rows"].items():
        for name, value in row.items():
            assert abs(value - result["single"]["rows"][tag][name]) < 1e-13
        if docs is not None:
            np.testing.assert_allclose(
                result["single"]["details"][tag]["byTrial"],
                original["details"][tag]["byTrial"],
                rtol=0,
                atol=1e-13,
            )
    return result


def report(lock):
    blocks, panels, docs, ref, held = materials(lock)
    models = training(blocks)
    records = {}
    parts = []
    for i, n in enumerate((*prev.TRIALS, 3086)):
        theta, ensemble, subsets = select(models, i)
        existing = ref["training"][str(n)] if i < 5 else ref["fullFit"]
        np.testing.assert_array_equal(theta, existing["theta"])
        panel = panels[i] if i < 5 else transfer(held["prior"])
        tables, err, rates = evaluate(panel, theta, ensemble)
        parts.append(tables)
        records[n] = {
            "training": [[prev.TRIALS[j] for j in s] for s in subsets],
            "prefix": err,
            "agreement": rates,
        }
        print(n, err, file=sys.stderr, flush=True)
    return {
        "run": 3162,
        "source": lock,
        "names": score.NAMES,
        "epsilon": EPS,
        "trials": prev.TRIALS,
        "coefficients": [
            {"ids": [prev.TRIALS[j] for j in key], "theta": t.tolist(), "error": e}
            for key, (t, e) in models.items()
        ],
        "records": records,
        "development": summary(parts[:5], ref, docs),
        "transfer": summary(parts[5:], held),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
