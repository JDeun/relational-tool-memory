"""R1848. Localize information loss on verified training twins, never held labels."""

import json

import numpy as np
import rtm_trust_analog_direction as fit
import rtm_twin_trial as run
import torch

LOCK = "100b9e4b6cb3298d564da4fd09d8dc9ae1e694ffec535a4bcf7f041ab95e584a"


def limit(windows, rate):
    assert 0 <= rate <= 0.5 and windows
    # Earlier replies have already been corrected. Current information is
    # useful only if its channel distinguishes the still-equiprobable worlds.
    errors = np.array(
        [0.0 if w == "past" else rate if w == "current" else 0.5 for w in windows]
    )
    return {
        "accuracy": float(1 - errors.mean()),
        "brier": float((errors * (1 - errors)).mean()),
    }


def timing(first, t):
    if first == 64:
        return "never"
    return "past" if first < t else "current" if first == t else "future"


def events():
    assert fit.mem.data.seal.sha(fit.PATH) == LOCK
    archive, key = run.published()
    rows, y = fit.mem.inputs()
    stage, training = fit.aux.targets(y)
    assert key == training
    z, q = rows["train"]
    with (
        np.load(fit.mem.PATH, allow_pickle=False) as bank,
        np.load(fit.mem.data.PATH, allow_pickle=False) as source,
        np.load(fit.PATH, allow_pickle=False) as raw,
    ):
        steps = source["trainSteps"]
        x0, x1, _ = fit.aux.learn.inputs(
            rows["train"], rows["train"], y, bank["trainIndex"], bank["trainDistance"]
        )
        before = fit.paired(x0, stage)
        after = fit.paired(x1, stage)
        np.testing.assert_array_equal(after, raw["pairedMaxGap"])
    phase = stage.numpy().reshape(128, 7)
    results = []
    error = 0.0
    for family, v in enumerate(run.versions[:4]):
        left, right = [archive["entries"][str(a)] for a in (v, v + 4)]
        assert left["matched"] == right["matched"]
        for i, g in enumerate(np.flatnonzero(left["matched"][:16])):
            a, c = left["cells"][g], right["cells"][g]
            x, r = [archive["audit"][str(n)][g] for n in (v, v + 4)]
            diff = run.paths.pair_check(a, c, x, r)
            first = int(diff.min())
            h = family * 8 + i
            for off, s in ((0, x), (32, r)):
                np.testing.assert_array_equal(steps[h + off], a["steps"][:7])
                np.testing.assert_array_equal(
                    phase[h + off], np.minimum(3, np.array(s["phase"])[steps[h + off]])
                )
            for k, t in enumerate(steps[h]):
                if phase[h, k] not in (1, 2):
                    continue
                window = timing(first, t)
                idx = len(results)
                if window != "past":
                    order = [1, 0] if window == "current" else [0, 1]
                    error = max(
                        error,
                        float(np.max(abs(z[:, h, k] - z[order + [2], h + 32, k]))),
                        float(np.max(abs(q[:, h, k] - q[order, h + 32, k]))),
                    )
                results.append(
                    {
                        "history": h,
                        "slot": k,
                        "step": int(t),
                        "firstDifference": first,
                        "window": window,
                        "beforeIdentical": int((before[:, idx] == 0).sum()),
                        "afterIdentical": int((after[:, idx] == 0).sum()),
                    }
                )
    assert error < 1e-10 and len(results) == 69
    return results, error, key


def report():
    data, err, key = events()
    equal = [r for r in data if r["afterIdentical"] == 8]
    assert len(equal) == 42

    def summary(group):
        windows = [r["window"] for r in group]
        return {
            "counts": {
                k: windows.count(k) for k in ("past", "current", "future", "never")
            },
            "oracle": {
                label: limit(windows, e)
                for label, e in (("masked", 0.5), ("noisy", 0.1), ("original", 0))
            },
            "beforeIdentical": sum(r["beforeIdentical"] == 8 for r in group),
            "afterIdentical": sum(r["afterIdentical"] == 8 for r in group),
        }

    return {
        "run": 1848,
        "trainingOnly": True,
        "source": LOCK,
        "training": key,
        "maxError": err,
        "all": summary(data),
        "identical": summary(equal),
        "events": data,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
