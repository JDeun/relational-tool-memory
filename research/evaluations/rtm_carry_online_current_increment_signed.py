"""R3147–3151. Train signed trust updates on the full span of the correction."""

import json
import sys

import numpy as np
import rtm_carry_online_current_increment_retain_folds as folds
import torch

fit, prev, score = folds.fit, folds.prev, folds.score
frozen = fit.frozen
SOURCE = folds.SOURCE.with_name("rtm-autoresearch-3146-retain-folds.json")
MODES = ("both", "strengthen", "weaken")


def outputs(x, z, theta, p, base, full, live):
    coeff = np.einsum("hpmk,mkj->hpmj", z, theta)
    off = np.broadcast_to(theta[:4, 0, :], (*z.shape[:2], 4, 10))
    combined = np.concatenate([coeff, off, np.zeros_like(off[:, :, :1])], axis=2)
    u = np.einsum("hpmj,hptj->mhpt", combined, x)
    assert not u[:, ~live].any()
    low, high = np.minimum(base, full), np.maximum(base, full)
    assert (p[live] >= low[live] - 1e-12).all() and (
        p[live] <= high[live] + 1e-12
    ).all()
    changed = (p + u * (full - base)).clip(low, high)
    both = np.where(u == 0, p, changed)
    increase = np.where(u > 0, both, p)
    decrease = np.where(u < 0, both, p)
    assert not (both - p)[:, ~live].any()
    np.testing.assert_array_equal(both[-1], p)
    assert np.all((increase - p) * (full - base) >= -1e-13)
    assert np.all((decrease - p) * (full - base) <= 1e-13)
    return both, increase, decrease


def prepare(n, i, data, features, raw, docs, ref):
    original, b, y, masks, steps, flips = data[0][1]
    d, stops, _, choices, key = prev.read.panels.archive.inputs(n)
    assert key == ref["trials"][str(n)]
    h, path = np.indices(flips.shape)
    z = fit.signal(raw[i], features[1])
    p = fit.train.baseline(n, docs, features, original, b)
    blocks = []
    rows = []
    for t, stop in enumerate(stops):
        chosen = choices[h, path, stop]
        full = d["verified"][h, path, chosen]
        x, live = fit.design(steps, stop, flips, chosen, b, d["verified"])
        fixed = original[:, t, :, frozen.extra.BASE]
        np.testing.assert_array_equal(fixed[live], p[:, t][live])
        blocks.append(fit.moments(x, z[:, t], full - b, y[:, None, :] - fixed))
        rows.append((x, z[:, t], p[:, t], full, live))
    return blocks, (rows, b, y, masks, steps, flips)


def evaluate(panel, theta):
    entries, b, y, masks, steps, flips = panel
    tables = {k: {} for k in MODES}
    errors = []
    for schedule, (x, z, p, full, live) in zip(frozen.SCHEDULES, entries, strict=True):
        predictions = outputs(x, z, theta, p, b, full, live)
        values = []
        for mode, pred in zip(MODES, predictions, strict=True):
            n, err = fit.train.b.delay.prefix.audit(
                np.moveaxis(pred, 0, -1), steps, flips
            )
            assert n > 0 and err < 1e-10
            errors.append(err)
            gain = np.average(
                (b - y[:, None, :]) ** 2 - (pred - y[:, None, :]) ** 2,
                axis=2,
                weights=fit.trial.W,
            )
            values.append(gain - gain[-1])
            for i, env in enumerate(("usual", "shifted")):
                s = slice(128 * i, 128 * (i + 1))
                for phase, mask in zip(prev.bounds.PHASES, masks, strict=True):
                    tables[mode][f"{env}/{schedule}/{phase}"] = (
                        int(mask[s].sum()),
                        gain[:, s][:, mask[s]].mean(1),
                    )
        np.testing.assert_allclose(values[0], values[1] + values[2], atol=1e-13, rtol=0)
    return tables, max(errors)


def report(lock):
    assert fit.trial.seal.sha(SOURCE) == lock
    original = json.loads(SOURCE.read_text())
    assert fit.trial.seal.sha(folds.SOURCE) == original["source"]
    ref = json.loads(folds.SOURCE.read_text())
    assert fit.trial.seal.sha(score.SOURCE) == ref["source"]
    saved = json.loads(score.SOURCE.read_text())
    docs = frozen.weights()
    raw, _ = frozen.refit.port.signals(saved["ports"])
    data, features = frozen.first.prior.materials()
    blocks, panels = zip(
        *(
            prepare(n, i, data[i], features[i], raw, docs, saved)
            for i, n in enumerate(prev.TRIALS)
        ),
        strict=True,
    )
    parts = []
    records = {}
    for i, n in enumerate(prev.TRIALS):
        theta, record = folds.solve(blocks, i)
        assert n not in record["trained"]
        tables, record["prefix"] = evaluate(panels[i], theta)
        record["theta"] = theta.tolist()
        records[n] = record
        parts.append(tables)
    results = {}
    for mode in MODES:
        rows, details, decision = folds.aggregate([a[mode] for a in parts], docs)
        better = {
            n: [
                tag
                for tag, v in rows.items()
                if tag.endswith("/all") and v[n] > original["rows"][tag][n]
            ]
            for n in frozen.CANDIDATES
        }
        results[mode] = {
            "rows": rows,
            "details": details,
            "decisions": decision,
            "improved": better,
        }
    theta, record = folds.solve(blocks, None)
    record["theta"] = theta.tolist()
    return {
        "run": 3151,
        "source": lock,
        "names": score.NAMES,
        "training": records,
        "fullFit": record,
        "results": results,
        "trials": prev.TRIALS,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
