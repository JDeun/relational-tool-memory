"""R1745. Evaluate the stochastic training policy without mixing predictions."""

import json
import sys

import numpy as np
import rtm_trust_cause_stop_limit as limit
import rtm_trust_cause_stop_trial as trial
import torch

study, reader = trial.study, trial.seal.reader
fit, early = reader.fit, reader.early
DEV = "c623ca6d9491ee6a29b919d6a1ba0ff505321887ab3d93c1e9ad3863f29e7f71"


def datasets(ref):
    path = trial.panel.root / "rtm-autoresearch-1733-stop.json"
    assert reader.sha(path) == DEV
    key, y, _, valid, _ = study.held()
    doc = json.loads(path.read_bytes())
    assert doc["seal"] == key
    yield "development", doc, early.read(), y, valid, fit.PATH, reader.WEIGHTS
    path = trial.panel.root / "rtm-autoresearch-1744-trial.json"
    assert reader.sha(path) == ref
    doc = json.loads(path.read_bytes())
    items, key, data, _ = trial.seal.load()
    assert doc["seal"] == key
    y = []
    for item in items:
        v = item["version"]
        path = trial.seal.target(v)
        assert reader.sha(path) == doc["source"][str(v)]["sha256"]
        y.append(trial.decode(item, trial.panel.b.fresh.read(path), key)[0])
    valid = np.array([e["matched"] for e in items], bool).ravel()
    yield (
        "fresh",
        doc,
        data,
        np.stack(y).reshape(256, 64),
        valid,
        reader.PATH,
        json.loads(trial.seal.SEAL.read_bytes())["files"][reader.PATH.name],
    )


def expected(gain, prob):
    assert gain.shape == prob.shape and prob.min() >= 0
    np.testing.assert_allclose(prob.sum(2), 1, rtol=0, atol=1e-13)
    return (gain * prob).sum(-1) @ early.MASS


def score(doc, data, y, valid, path, lock, counts):
    assert reader.sha(path) == lock
    with np.load(path, allow_pickle=False) as f:
        offsets = torch.from_numpy(f["offset"])
        original = dict(zip(f["names"].tolist(), f["chosen"], strict=True))
    _, margin = fit.features(data, reader.limits())
    loss, _, gain = study.paths(data, y)
    ceiling, _ = limit.solve(gain, early.MASS)
    baseline = loss.sum(2) @ early.MASS
    del loss
    results = {}
    timing = {}
    hard = {}
    for k, v in zip(fit.fit.ARMS, offsets, strict=True):
        m = margin + fit.expand(v.reshape(2, 256, 8))
        c = fit.choose(m)
        np.testing.assert_array_equal(c, original[k])
        hard[k] = (
            baseline - np.take_along_axis(gain, c[:, :, None], 2)[:, :, 0] @ early.MASS
        ) / 64
        prob = fit.chances(m).numpy()
        for t in range(8):
            view = prob[:, :, t].reshape(len(y), 2 ** (t + 1), -1)
            np.testing.assert_allclose(
                view, np.broadcast_to(view[:, :, :1], view.shape), rtol=0, atol=1e-14
            )
        earned = expected(gain, prob)
        assert (earned <= ceiling + 1e-10).all()
        results[k] = (baseline - earned) / 64
        timing[k] = prob[:, :, -1] @ early.MASS
    np.testing.assert_array_equal(results["no_episode"], results["no_relation"])
    results["hardInternal"] = hard["internal"]
    results["upper"] = (baseline - ceiling) / 64
    out = {}
    for name, start in (("usual", 0), ("shifted", 128)):
        ids = np.flatnonzero(valid[start : start + 128]) + start
        assert ids.size == 64
        ref = doc["panels"][name]
        for k, d in hard.items():
            assert abs(d[ids].mean() - ref["brier"][k]) < 1e-12

        def compare(d, ids=ids):
            # Lift a per-history mean to its 64 requests for the same bootstrap weights.
            v = np.broadcast_to(d[ids].reshape(4, 2, 8, 1), (4, 2, 8, 64))
            return study.compare(v, np.ones_like(v, bool), counts)

        stats = {
            k: compare(v - results["internal"])
            for k, v in results.items()
            if k != "internal"
        }
        best = min(
            v
            for k, v in ref["brier"].items()
            if k in early.NAMES or k.startswith("at") or k == "uniform"
        )
        final = float(timing["internal"][ids].mean())
        out[name] = {
            "brier": {k: float(v[ids].mean()) for k, v in results.items()},
            "vs": stats,
            "maxAboveDirectTiming": float(best - results["upper"][ids].mean()),
            "last": {k: float(v[ids].mean()) for k, v in timing.items()},
            "hardLast": ref["timing"]["internal"][-1],
            "earlier": final < ref["timing"]["internal"][-1],
            "beatsDirectAndPermuted": all(
                study.trial.grade.score.better(stats[k]) for k in ("direct", "permuted")
            ),
        }
    return out


def report(ref):
    counts = study.trial.grade.prev.previous.old.earlier.score.draws()
    return {
        "run": 1745,
        "source": ref,
        "dev": DEV,
        "results": {k: score(*args, counts) for k, *args in datasets(ref)},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
