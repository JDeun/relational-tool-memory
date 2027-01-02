"""R2023. Future delivery suffix checks and within-reader counterfactuals."""

import json
import sys

import numpy as np
import rtm_carry_delivery_reliability_retention_trial as paired
import torch

study = paired.study
trial = paired.trial
model = study.model
source = study.source
W = trial.prior.WEIGHTS["mixture"]
NAMES = model.KINDS
REFERENCE = source.PATH.with_name("rtm-autoresearch-2022-reliability-retention.json")


def audit_decisions(decisions):
    ranks, locs = decisions.astype(int).transpose(1, 0, 2)
    assert (
        ranks.shape[1] == 256
        and (locs >= 0).all()
        and (locs <= ranks).all()
        and (ranks < 8).all()
    )
    # At each check, reveal the queried index if the lookup has occurred.
    # All suffixes of the same observable prefix must agree on that event.
    for n in range(1, 9):
        observed = np.where(ranks < n, 8 * ranks + locs, -1)
        np.testing.assert_array_equal(observed, observed[:, np.arange(256) % (1 << n)])
    return int(ranks.size)


def pairs(paths, count):
    i, j = np.triu_indices(paths.shape[1], 1)
    different = paths[:, i] ^ paths[:, j]
    h, k, t = np.where((different[..., None] % (1 << count[:, None, :])) == 0)
    return (h, i[k], t), (h, j[k], t), int(np.count_nonzero(different[h, k]))


def discrepancy(arr, left, right, limit=0.0):
    a, b = arr[left], arr[right]
    if limit == 0.0:
        np.testing.assert_array_equal(a, b)
        return 0.0
    maximum = float(np.max(abs(a - b), initial=0.0))
    assert maximum <= limit, (maximum, limit)
    return maximum


def inputs():
    data = source.data
    assert trial.sha(data.old.PATH) == data.LOCK
    assert (
        trial.sha(data.run.PATH)
        == "8951d4b60c36c5e4ef4f82603c9c31fcc28db1bf92cb0b8c9e27e5e9477f3302"
    )
    assert trial.sha(source.PATH) == model.LOCK
    assert trial.sha(model.train.source.PATH) == model.train.LOCK
    with np.load(data.old.PATH, allow_pickle=False) as f:
        decisions = f["decisions"]
    rows = audit_decisions(decisions)
    with np.load(data.run.PATH, allow_pickle=False) as f:
        steps = f["steps"]
        original = f["original"]
    with np.load(model.train.source.PATH, allow_pickle=False) as f:
        paths = f["test_paths"]
    np.testing.assert_array_equal(paths, data.sample(384, 199602))
    count = (steps[:, :, None] <= np.arange(64)).sum(1)
    left, right, different = pairs(paths, count)
    with np.load(source.PATH, allow_pickle=False) as f:
        slot, x, state, keep = (f["test_" + k] for k in ("slot", "x", "state", "keep"))
    idx = study.first_index(slot)
    i, j, t = np.where(slot != 0)
    loc = slot[i, j, t].astype(int) - 1
    word = original[i] ^ paths[i, j]
    rank = decisions[i, 0, word].astype(int)
    verified = decisions[i, 1, word].astype(int)
    assert (
        (rank < count[i, t]).all()
        and (loc < count[i, t]).all()
        and (loc != verified).all()
    )
    np.testing.assert_array_equal(x[i, j, t, 0, 0], (word >> loc) & 1)
    np.testing.assert_array_equal(x[i, j, t, 1, 4], (paths[i, j] >> verified) & 1)
    np.testing.assert_array_equal(x[i, j, t, 1, 6], (t - steps[i, rank]) / 64)
    audit = {
        "decisions": rows,
        "pairTimes": len(left[0]),
        "differentSuffix": different,
        "activeDifferentSuffix": int(
            np.count_nonzero((slot[left] != 0) & (paths[left[:2]] != paths[right[:2]]))
        ),
        "max": {
            "slot": discrepancy(slot, left, right),
            "index": discrepancy(idx, left, right),
            "inputs": discrepancy(x, left, right, 1e-10),
            "state": discrepancy(state, left, right, 1e-10),
            "keep": discrepancy(keep, left, right, 1e-10),
        },
    }
    assert audit["activeDifferentSuffix"] > 0
    seen = count[:, None, :]
    later = idx < np.arange(64)
    changed = seen > np.take_along_axis(seen, idx, axis=2)
    groups = {
        "first": (slot != 0) & ~later,
        "same": later & ~changed,
        "new": later & changed,
    }
    np.testing.assert_array_equal(sum(groups.values()), (slot != 0).astype(int))
    return audit, left, right, idx, state, keep, groups


def restore(lock):
    assert trial.sha(REFERENCE) == lock
    saved = json.loads(REFERENCE.read_text())
    audit, left, right, idx, state, keep, groups = inputs()
    pred = []
    signals = []
    for arm in study.ARMS:
        tag = saved["arms"][arm]["source"]
        _, p = paired.validate(arm, tag)
        with np.load(study.output(arm), allow_pickle=False) as f:
            s = f["scores"]
        for k, a, eps in (("score", s, 1e-8), ("forecast", p, 1e-10)):
            audit["max"][arm + k] = discrepancy(np.moveaxis(a, 0, -1), left, right, eps)
        pred.append(p[:-1])
        signals.append(s)
    reuse = np.take_along_axis(signals[1], idx[None], axis=3)
    v = model.apply_score(
        torch.from_numpy(state), torch.from_numpy(reuse), torch.from_numpy(keep)
    ).numpy()
    np.testing.assert_allclose(
        v[:, groups["first"]], pred[1][:, groups["first"]], rtol=0, atol=2e-14
    )
    for a in (*pred, v):
        np.testing.assert_array_equal(a[-1], keep)
    return (
        saved,
        audit,
        groups,
        np.stack([pred[0], v, pred[1]]),
        np.stack([signals[0], reuse, signals[1]]),
        keep,
        state,
    )


def measure(delta, mask, draws):
    n = np.einsum("hpt,p->h", mask, W)
    total = np.einsum("hpt,p->h", delta * mask, W)
    assert n.sum() > 0
    selected = draws @ n
    assert selected.min() > 0
    samples = draws @ total
    return {
        "weightedCount": float(n.sum()),
        "contribution": float(total.sum() / 24576),
        "conditional": float(total.sum() / n.sum()),
        "bounds": np.quantile(samples / selected, [0.025, 0.975]).tolist(),
        "panelContributions": (total.reshape(3, 128).sum(1) / 8192).tolist(),
    }


def report(lock):
    saved, audit, groups, pred, _, _, _ = restore(lock)
    y, _ = trial.trial.evidence()
    losses = (pred - y) ** 2
    draws = trial.prior.paired.draws()
    rows = {}
    for j, name in enumerate(NAMES):
        p, q, r = losses[:, j]
        row = {}
        for key, d in (("train", q - p), ("reuse", r - q), ("total", r - p)):
            row[key] = {k: measure(d, m, draws) for k, m in groups.items()}
            row[key]["all"] = measure(d, np.ones_like(d, dtype=bool), draws)
            assert (
                abs(
                    sum(row[key][k]["contribution"] for k in groups)
                    - row[key]["all"]["contribution"]
                )
                < 1e-13
            )
        assert abs(row["reuse"]["first"]["conditional"]) < 1e-13
        exp = [saved["arms"][a]["cases"]["mixture"]["brier"][name] for a in study.ARMS]
        assert abs(row["total"]["all"]["contribution"] - (exp[1] - exp[0])) < 1e-12
        rows[name] = row
    return {
        "run": 2023,
        "source": lock,
        "development": True,
        "newTargets": 0,
        "audit": audit,
        "rows": rows,
        "predictionMet": rows["internal"]["reuse"]["new"]["conditional"] < 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
