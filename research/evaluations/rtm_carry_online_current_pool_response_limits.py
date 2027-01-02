"""R2899–2902. Outcome-aware upper bounds, only on the original five panels."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_transfer_score as prev
import torch

old, read, policy = prev.old, prev.read, prev.policy
PHASES = old.PHASES
PARTS = ("wrongLater", "wrongEarly", "correctLater", "correctEarly")
KEYS = ("actual", "both", "wrong", "later", "active", *PARTS)
ROOT = old.cohorts.ROOT


def contributions(y, b, f, current, wrong, live, active):
    assert not (live & ~active).any()
    np.testing.assert_array_equal(current[~active], b[~active])
    assert (
        (current >= np.minimum(b, f) - 1e-12) & (current <= np.maximum(b, f) + 1e-12)
    ).all()
    cost = (current - y) ** 2
    base = (b - y) ** 2
    actual = base - cost
    best = np.maximum(base - np.minimum(cost, (f - y) ** 2), 0)
    assert (best >= actual - 1e-12).all()
    areas = [wrong & live, wrong & active, live, active]
    group = [areas[0], areas[1] & ~live, ~wrong & live, ~wrong & active & ~live]
    np.testing.assert_array_equal(np.sum(group, 0), active)
    upper = [np.where(m, best, actual) for m in areas]
    for a, c in ((0, 1), (0, 2), (1, 3), (2, 3)):
        assert (upper[c] >= upper[a] - 1e-12).all()
    assert upper[3].min() >= -1e-12
    parts = [actual * m for m in group]
    np.testing.assert_array_equal(np.sum(parts, 0), actual)
    return np.stack([actual, *upper, *parts])


def outcomes(n, lock, ids):
    m = old.data.TRIALS[n]
    path = ROOT / f"rtm-autoresearch-{n}-{m.__name__.split('_')[-2]}.json"
    assert m.seal.sha(path) == lock
    summary = json.loads(path.read_text())
    entries = m.panel.b.fresh.read(m.panel.PATH)["entries"]
    labels = []
    for e in entries:
        attempts = m.panel.prior.panel.attempts(e)
        assert len(set(attempts)) == len(attempts) == 2048 and ids.isdisjoint(attempts)
        ids.update(attempts)
        v = e["version"]
        target = m.seal.target(v)
        assert m.seal.sha(target) == summary["sources"][str(v)]["sha256"]
        labels.append(m.decode(e, m.panel.b.fresh.read(target), summary["seal"]))
    y, phase = [np.concatenate(a) for a in zip(*labels, strict=True)]
    assert y.shape == (256, 64) and np.isin(y, (0, 1)).all()
    matched = np.array([e["matched"] for e in entries], bool).reshape(256, 1)
    novel = np.array([e["data"]["novel"] for e in entries], bool).reshape(256, 1)
    masks = np.stack(
        (
            np.ones_like(phase, bool),
            matched & (phase == 3),
            phase == 1,
            phase == 2,
            phase == 4,
            np.broadcast_to(novel, phase.shape),
        )
    )
    return y, masks


def panel(n, lock, ids, methods, scalar, idx):
    pred, _ = prev.prev.forecasts(n, methods, scalar, idx)
    values, _ = policy.policy(n, pred)
    d, stops, pair, live, _, _ = read.load(n)
    y, masks = outcomes(n, lock, ids)
    h, p = np.indices((256, 9))
    scores = []
    for t, stop in enumerate(stops):
        row = dict(zip(("gated", *policy.CONTROLS), values[t], strict=True))
        pos = h, p, stop
        wrong = pair[pos][..., 0, 1, 3].astype(bool)[..., None]
        active = np.arange(64) >= d["steps"][h, stop, None] + 2
        v = contributions(
            y[:, None], row["none"], row["full"], row["gated"], wrong, live[pos], active
        )
        scores.append(np.einsum("khpt,p->kht", v, old.W))
    return np.einsum("skht,lht->sklh", np.stack(scores), masks), masks.sum(-1)


def report(lock):
    path = ROOT / "rtm-autoresearch-2878-transfer.json"
    assert prev.fit.model.sha(path) == lock
    source = json.loads(path.read_text())
    baseline = ROOT / "rtm-autoresearch-2769-verification.json"
    assert prev.fit.model.sha(baseline) == old.BASELINE
    hashes = json.loads(baseline.read_text())["hashes"]
    methods, scalar, idx, _ = prev.prev.material(prev.skip.LOCK)
    ids = set()
    counts = []
    for i, n in enumerate(read.panels.TRIALS):
        counts.append(panel(n, hashes[i], ids, methods, scalar, idx[i]))
        print(n, len(ids), file=sys.stderr, flush=True)
    assert len(ids) == 81920
    num, den = [np.stack(x) for x in zip(*counts, strict=True)]
    results = {}
    for i, env in enumerate(("usual", "shifted")):
        sl = slice(i * 128, (i + 1) * 128)
        for t, schedule in enumerate(old.cohorts.SCHEDULES):
            ref = source["profiles"][f"{env}/{schedule}/0.8B"]["vsNone"]
            for r, phase in enumerate(PHASES):
                a = num[:, t, :, r, sl].sum(-1)
                b = den[:, r, sl].sum(-1)
                assert b.min() > 0
                mean = a.sum(0) / b.sum()
                assert (
                    abs(mean[0] - ref[phase]) < 1e-13
                    and abs(mean[0] - mean[5:].sum()) < 1e-13
                )
                results[f"{env}/{schedule}/{phase}"] = {
                    "n": int(b.sum()),
                    "means": dict(zip(KEYS, mean.tolist(), strict=True)),
                    "byTrial": (a / b[:, None]).tolist(),
                }
    return {
        "run": 2902,
        "source": lock,
        "ids": len(ids),
        "names": KEYS,
        "rows": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), indent=2, sort_keys=True, allow_nan=False))
