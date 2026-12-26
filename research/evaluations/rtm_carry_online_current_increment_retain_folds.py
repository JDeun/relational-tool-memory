"""R3141–3146. Refit retained readouts without each historical trial."""

import json
import sys

import numpy as np
import rtm_carry_online_current_increment_retain_score as score
import torch

fit, frozen = score.fit, score.frozen
prev = fit.prev
SOURCE = score.SOURCE.with_name("rtm-autoresearch-3140-retain-score.json")


def panel(i, n, data, features, raw, docs, ref):
    original, b, y, masks, steps, flips = data[0][1]
    d, stops, _, choices, key = prev.read.panels.archive.inputs(n)
    assert key == ref["trials"][str(n)]
    base = fit.train.baseline(n, docs, features, original, b)
    h, path = np.indices(flips.shape)
    z = fit.signal(raw[i], features[1])
    blocks = []
    rows = []
    for t, stop in enumerate(stops):
        choice = choices[h, path, stop]
        x, live = fit.design(steps, stop, flips, choice, b, d["verified"])
        p = base[:, t]
        fixed = original[:, t, :, frozen.extra.BASE]
        np.testing.assert_array_equal(p[live], fixed[live])
        assert not x[~live].any()
        # Form all fit statistics directly on the fixed anchor, excluding
        # any dependency on the head used before the next observation.
        blocks.append(fit.moments(x, z[:, t], b - fixed, y[:, None, :] - fixed))
        rows.append((x, z[:, t], p, live))
    return blocks, (rows, b, y, masks, steps, flips)


def solve(blocks, skip):
    use = [i for i in range(5) if i != skip]
    pairs = [v for i in use for v in blocks[i]]
    theta, error = fit.solve(
        *(np.sum(part, axis=0) for part in zip(*pairs, strict=True))
    )
    return theta, {"trained": [prev.TRIALS[i] for i in use], "error": error}


def evaluate(fold, theta):
    rows, b, y, masks, steps, flips = fold
    out = {}
    checks = []
    for schedule, (x, z, p, live) in zip(frozen.SCHEDULES, rows, strict=True):
        pred = score.predict(x, z, theta, p, b)
        assert not (pred - p)[:, ~live].any()
        np.testing.assert_array_equal(pred[-1], p)
        n, err = fit.train.b.delay.prefix.audit(np.moveaxis(pred, 0, -1), steps, flips)
        checks.append([n, err])
        assert err < 1e-10 and n > 0
        gain = np.average(
            (b - y[:, None, :]) ** 2 - (pred - y[:, None, :]) ** 2,
            axis=2,
            weights=fit.trial.W,
        )
        for i, env in enumerate(("usual", "shifted")):
            s = slice(i * 128, (i + 1) * 128)
            for label, mask in zip(prev.bounds.PHASES, masks, strict=True):
                val = gain[:, s][:, mask[s]].mean(1)
                out[f"{env}/{schedule}/{label}"] = (int(mask[s].sum()), val)
    return out, checks


def reverse(rows, name):
    return all(
        (v[name] - v["start"]) * (1 if k.startswith("shifted/") else -1) > 0
        for k, v in rows.items()
        if k.endswith("/all")
    )


def aggregate(by, docs):
    rows = {}
    trials = [{} for _ in by]
    details = {}
    for tag in by[0]:
        counts, values = map(np.array, zip(*(item[tag] for item in by), strict=True))
        expected = docs[0]["rows"][tag]
        np.testing.assert_array_equal(counts, expected["counts"])
        np.testing.assert_allclose(
            values[:, -1], np.array(expected["byTrial"])[:, -1, 0], rtol=0, atol=1e-13
        )
        mean = np.average(values, axis=0, weights=counts)
        rows[tag] = dict(zip(score.NAMES, mean.tolist(), strict=True))
        for t, v in zip(trials, values, strict=True):
            t[tag] = dict(zip(score.NAMES, v.tolist(), strict=True))
        details[tag] = {"counts": counts.tolist(), "byTrial": values.tolist()}
    decision = score.compare(rows)
    for name, row in decision.items():
        row["reversal"] = reverse(rows, name)
        row["repeats"] = [
            prev.TRIALS[i] for i, d in enumerate(trials) if reverse(d, name)
        ]
        row["bothWins"] = sum(
            v[name] > max(v[name + "-fast"], v[name + "-off"])
            for k, v in rows.items()
            if k.endswith(("/all", "/matchedReturn"))
        )
    return rows, details, decision


def report(lock):
    assert fit.trial.seal.sha(SOURCE) == lock
    r = json.loads(SOURCE.read_text())
    assert r["source"] == fit.trial.seal.sha(score.SOURCE)
    ref = json.loads(score.SOURCE.read_text())
    docs = frozen.weights()
    raw, _ = frozen.refit.port.signals(ref["ports"])
    data, features = frozen.first.prior.materials()
    blocks, panels = zip(
        *(
            panel(i, n, data[i], features[i], raw, docs, ref)
            for i, n in enumerate(prev.TRIALS)
        ),
        strict=True,
    )
    combined, _ = solve(blocks, None)
    delta = float(abs(combined - np.asarray(ref["theta"])).max())
    assert delta < 1e-11
    by = []
    folds = {}
    for i, n in enumerate(prev.TRIALS):
        theta, record = solve(blocks, i)
        assert n not in record["trained"] and len(record["trained"]) == 4
        values, record["prefix"] = evaluate(panels[i], theta)
        record["theta"] = theta.tolist()
        folds[n] = record
        by.append(values)
    rows, details, decision = aggregate(by, docs)
    return {
        "run": 3146,
        "source": lock,
        "trials": prev.TRIALS,
        "names": score.NAMES,
        "restore": delta,
        "folds": folds,
        "rows": rows,
        "details": details,
        "decisions": decision,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
