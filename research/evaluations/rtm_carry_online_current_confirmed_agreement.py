"""R2925–2930. Adjust verified updates as observable recovery estimates evolve."""

import json
import sys

import numpy as np
import rtm_carry_online_current_confirmed_limits as fresh
import torch

limits = fresh.limits
prev, read, old = limits.prev, limits.read, limits.old
NAMES = ("original", "agreement", "wrong", "both", "fixedAgreement")
PRIMARY = ("0.8B", "gatedDirect", "relationOff")


def factors(z, steps, chosen, wrong, stop):
    assert (
        z.shape == (len(steps), wrong.shape[1], 8)
        and z.min() >= 0
        and z.max() <= 1 + 1e-12
    )
    h, p = np.indices(stop.shape)
    assert ((0 <= chosen) & (chosen <= stop) & (stop < 4)).all()
    t = np.arange(64)
    count = (steps[:, :, None] <= t).sum(1)
    recent = np.take_along_axis(z, np.maximum(0, count - 1)[:, None, :], axis=2)
    anchor = z[h, p, chosen, None]
    after = steps[h, stop, None] + 2
    received = (steps[:, :, None] == t).any(1)[:, None, :]
    eligible = ((t >= after) & received).cumsum(-1) > 0
    gap = np.clip(recent - anchor, 0, 1) * eligible
    right = ~wrong[..., None]
    return np.stack(
        [np.zeros_like(gap), gap * right, gap * (~right), gap, 0.11 * eligible * right]
    )


def score(d, stops, pick, values, y, masks):
    out = []
    errors = []
    for t, stop in enumerate(stops):
        chosen = pick[t]
        wrong = ((d["flips"] >> chosen) & 1).astype(bool)
        rates = factors(d["x"][..., 1, 1], d["steps"], chosen, wrong, stop)
        methods = values[t]
        b = methods["none"]
        p = np.stack([methods[k] for k in PRIMARY])
        adjusted = p[:, None] + rates * (b - p[:, None])
        assert adjusted.min() >= -1e-11 and adjusted.max() <= 1 + 1e-11
        np.testing.assert_array_equal(adjusted[:, 0], p)
        v = np.concatenate([rates, adjusted.reshape(-1, *b.shape)])
        count, err = prev.prev.score.trial.prefix.audit(
            np.moveaxis(v, 0, -1), d["steps"], d["flips"]
        )
        assert count > 0 and err < 1e-10
        errors.append([count, err])
        loss = (adjusted - y[:, None, :]) ** 2
        delta = loss[1:] - loss[0]
        for i in (1, 4):
            np.testing.assert_array_equal(delta[:, i], delta[:, 0])
        gain = (b - y[:, None, :]) ** 2 - loss[0]
        np.testing.assert_allclose(
            gain[3], gain[1] + gain[2] - gain[0], atol=1e-14, rtol=0
        )
        out.append(np.einsum("khpt,p->kht", gain, old.W))
    return np.einsum("skht,lht->sklh", np.stack(out), masks), masks.sum(-1), errors


def archived(n, lock, ids, methods, scalar, idx):
    pred, _ = prev.prev.forecasts(n, methods, scalar, idx)
    values, _ = prev.policy.policy(n, pred)
    d, stops, _, j, _ = read.panels.archive.inputs(n)
    m = old.data.TRIALS[n]
    path = m.seal.read.data.PATH if n in (2397, 2465) else m.frozen.data.PATH
    with np.load(path) as f:
        d["x"] = f["x"]
    h, p = np.indices((256, 9))
    picked = np.stack([j[h, p, stop] for stop in stops])
    rows = [dict(zip(("gated", *prev.policy.CONTROLS), v, strict=True)) for v in values]
    for row in rows:
        row["0.8B"] = row["gated"]
    return score(d, stops, picked, rows, *limits.outcomes(n, lock, ids))


def summarize(stats, ref):
    num, den, checks = zip(*stats, strict=True)
    num = np.stack(num)
    den = np.stack(den)
    results = {}
    for i, env in enumerate(("usual", "shifted")):
        sl = slice(i * 128, (i + 1) * 128)
        for t, schedule in enumerate(old.cohorts.SCHEDULES):
            for r, phase in enumerate(limits.PHASES):
                key = f"{env}/{schedule}/{phase}"
                b = den[:, r, sl].sum(-1)
                a = num[:, t, :, r, sl].sum(-1)
                assert b.min() > 0
                mean = a.sum(0) / b.sum()
                assert abs(mean[0] - ref[key]["means"]["actual"]) < 1e-13
                results[key] = {
                    "means": dict(zip(NAMES, mean.tolist(), strict=True)),
                    "byTrial": (a / b[:, None]).tolist(),
                }
    return {"checks": checks, "rows": results}


def report(locks):
    assert len(locks) == 2
    sources = []
    for path, lock in zip(("2902-limits", "2924-limits"), locks, strict=True):
        file = limits.ROOT / f"rtm-autoresearch-{path}.json"
        assert prev.fit.model.sha(file) == lock
        sources.append(json.loads(file.read_text()))
    _, _, doc, y, masks, _, _ = fresh.material(sources[1]["locks"])
    rows = [dict(zip(fresh.trial.NAMES, v, strict=True)) for v in doc["forecast"]]
    with np.load(fresh.seal.frozen.data.PATH) as d:
        new = score(d, doc["stop"], doc["choices"], rows, y[:, 0], np.stack(masks))
    current = summarize([new], sources[1]["rows"]["0.8B"])
    baseline = limits.ROOT / "rtm-autoresearch-2769-verification.json"
    assert prev.fit.model.sha(baseline) == old.BASELINE
    hashes = json.loads(baseline.read_text())["hashes"]
    methods, scalar, idx, _ = prev.prev.material(prev.skip.LOCK)
    ids = set()
    stats = []
    for i, n in enumerate(read.panels.TRIALS):
        stats.append(archived(n, hashes[i], ids, methods, scalar, idx[i]))
        print(n, len(ids), file=sys.stderr, flush=True)
    assert len(ids) == 81920
    return {
        "run": 2930,
        "sources": locks,
        "names": NAMES,
        "current": current,
        "archived": summarize(stats, sources[0]["rows"]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1:]), sort_keys=True, indent=2, allow_nan=False))
