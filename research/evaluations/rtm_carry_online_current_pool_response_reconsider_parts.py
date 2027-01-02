"""R2951–2955. Attribute score changes to the original withholding state."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_reconsider as prior
import torch

STATES = ("trust", "partial", "withhold")
STAT = ("eligible", "moved", "boundedGain", "gain", "linear", "penalty")


def optimum(linear, penalty):
    assert (penalty >= 0).all() and not linear[penalty == 0].any()
    rate = np.divide(
        linear, 2 * penalty, out=np.zeros_like(linear), where=penalty > 0
    ).clip(0, 1)
    value = rate * (linear - rate * penalty)
    assert (value >= np.maximum(0, linear - penalty) - 1e-14).all()
    derivative = linear - 2 * rate * penalty
    np.testing.assert_allclose(
        rate, np.clip(rate + derivative, 0, 1), atol=1e-13, rtol=0
    )
    return rate, value


def parts(a, use, start, old, new, y):
    assert (a >= 0).all() and (a <= 1).all()
    states = np.stack([use & (a == 0), use & (a > 0) & (a < 1), use & (a == 1)])
    np.testing.assert_array_equal(states.sum(0), use)
    d = new - start
    assert not d[~use].any() and not (old - start)[~use].any()
    err = y - start
    g = err**2 - (y - new) ** 2
    old_gain = err**2 - (y - old) ** 2
    linear = 2 * err * d
    penalty = d * d
    np.testing.assert_allclose(g, linear - penalty, rtol=0, atol=1e-14)
    result = (
        np.stack([use, d != 0, old_gain, g, linear, penalty])[:, None] * states[None]
    )
    np.testing.assert_allclose(result[3].sum(0), g, rtol=0, atol=1e-14)
    return result


def trial(n, row, info, w):
    ((_, _, _, _), payload), a, delta = row
    start, _, y, masks, _, _ = payload
    d, stops, pair, live, _, _ = prior.read.load(n)
    assert n not in info["trained"] and len(info["trained"]) == 4
    old = prior.predict(row, np.array(w), "bounded")
    new = prior.predict(row, np.array(info["all"]["theta"]), "all")
    h, p = np.indices((256, 9))
    out = []
    for t, stop in enumerate(stops):
        pos = h, p, stop
        use = (pair[pos][..., 0, 1, 3, None] == 0) & live[pos]
        assert not delta[:, t][~use].any()
        assert not (use & (np.arange(64) < d["steps"][h, stop, None] + 2)).any()
        scores = []
        for j in range(len(prior.MODELS)):
            idx = (slice(None), t, slice(None), j)
            x = parts(a[:, t], use, start[idx], old[idx], new[idx], y[:, None])
            scores.append(np.einsum("cshpt,p->csht", x, prior.old.W))
        out.append(scores)
    return np.einsum("tmcsij,lij->tmcsli", np.stack(out), masks), masks.sum(-1)


def analyze(results, src):
    num, den = (np.stack(v) for v in zip(*results, strict=True))
    rows = {}
    errors = []
    for i, env in enumerate(("usual", "shifted")):
        sl = slice(i * 128, (i + 1) * 128)
        for t, schedule in enumerate(prior.old.cohorts.SCHEDULES):
            for r, phase in enumerate(prior.bounds.PHASES):
                key = f"{env}/{schedule}/{phase}"
                ref = src["rows"][key]
                n = den[:, r, sl].sum(-1)
                assert n.min() > 0
                sums = num[:, t, :, :, :, r, sl].sum(-1)
                means = sums.sum(0) / n.sum()
                original = np.array(ref["byTrial"])
                for method, col in ((1, 2), (3, 3)):
                    expected = original[:, :, method] - original[:, :, 0]
                    errors.append(
                        float(
                            abs(sums[:, :, col].sum(-1) / n[:, None] - expected).max()
                        )
                    )
                rows[key] = {}
                for name, stats in zip(prior.MODELS, means, strict=True):
                    q = ref["means"][name]
                    eligible, moved, old_change, gain, linear, penalty = stats
                    assert (moved <= eligible + 1e-14).all()
                    errors.extend(
                        [
                            abs(q["bounded"] - q["original"] - old_change.sum()),
                            abs(q["all"] - q["original"] - gain.sum()),
                        ]
                    )
                    rate, best = optimum(linear, penalty)
                    out = {k: v.tolist() for k, v in zip(STAT, stats, strict=True)}
                    out.update(
                        rate=rate.tolist(),
                        best=best.tolist(),
                        baseline=q["original"],
                        actual=q["all"],
                        ceiling=q["original"] + best.sum(),
                    )
                    rows[key][name] = out
    assert max(errors) < 1e-13
    return rows, len(errors), max(errors)


def report(lock):
    path = prior.ROOT / "rtm-autoresearch-2950-reconsider.json"
    assert prior.fit.model.sha(path) == lock
    source = json.loads(path.read_text())
    parent = prior.ROOT / "rtm-autoresearch-2938-agreement-fit.json"
    assert prior.fit.model.sha(parent) == source["source"]
    ref = json.loads(parent.read_text())
    data = prior.load()
    results = [
        trial(n, row, source["folds"][str(n)], ref["folds"][str(n)]["theta"])
        for n, row in zip(prior.TRIALS, data, strict=True)
    ]
    rows, count, error = analyze(results, source)
    return {
        "run": 2955,
        "source": lock,
        "states": STATES,
        "checks": count,
        "maxError": error,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
