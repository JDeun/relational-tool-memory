"""R3320–3324. Matched sensitivity across five training permutations."""

import json

import numpy as np
import rtm_carry_online_budget_orders as train
import torch

fit = train.fit
data = train.data
trial = train.trial
METHODS = trial.METHODS
FOCUS = ("mlp", "direct", "linearized", "full")
REF = data.root / "rtm-autoresearch-3312-refresh.json"


def read(seed, tests):
    path = train.output(seed)
    with (
        np.load(path) as f,
        np.load(fit.PATH) as orig,
        np.load(trial.update.PATH) as extra,
    ):
        assert str(f["source"]) == fit.prev.LOCK and int(f["seed"]) == seed
        assert tuple(f["inputs"]) == (data.sha(fit.PATH), data.sha(trial.update.PATH))
        assert f["ordinary"].tolist() == [6, 0]
        expected = np.arange(2560)
        np.random.default_rng(seed).shuffle(expected)
        np.testing.assert_array_equal(f["order"].ravel(), expected)
        for kind in fit.base.FIT:
            assert f["w_" + kind].shape == orig["w_" + kind].shape
            assert (
                f["loss_" + kind].shape == (640,)
                and np.isfinite(f["loss_" + kind]).all()
            )
        scores = []
        audit = []
        for name, x in zip(train.STAGES, tests, strict=True):
            audit.append(float(f[name + "_audit"].max()))
            assert audit[-1] < 1e-8 and not f[name + "_relationOff"].any()
            z = np.stack([f[name + "_" + k] for k in METHODS[:6]])
            assert z.shape == (6, len(x)) and np.isfinite(z).all()
            scores.append(fit.ratio(torch.from_numpy(z)).numpy())
        first = scores[0][:, orig["index"]]
        second = first.copy()
        second[(slice(None), *extra["positions"])] = scores[1][:, extra["index"]]
        assert (first[5] == 0.8).all() and (second[5] == 0.8).all()
        return first, second, audit


def summarize(rows):
    overall = np.stack([v for k, v in rows.items() if k.endswith("/all")])
    guard = np.stack([v for k, v in rows.items() if not k.endswith("/all")])
    assert overall.shape == (8, 10) and guard.shape == (40, 10)
    wins = (overall[:, 0, None] > overall[:, 1:]).sum(0)
    losses = (guard < 0).sum(0)
    mean = overall.mean(0)
    ok = (
        (wins >= 5).all()
        and (losses[0] <= losses[1:]).all()
        and (mean[0] > mean[1:]).all()
    )
    return {
        "conditionPass": bool(ok),
        "mean": mean.tolist(),
        "wins": wins.tolist(),
        "losses": losses.tolist(),
        "rows": {k: v.tolist() for k, v in rows.items()},
    }


def run():
    assert (
        data.sha(REF)
        == "a98ea6447c738db0f109a23c652acdaef7da7d48f1a8859d4c7240e52555d192"
    )
    ref = json.loads(REF.read_text())
    assert tuple(ref["methods"]) == METHODS
    d, features = fit.inputs()
    tests = train.stages(d, features)
    counts = list(map(len, tests))
    assert counts == ref["unique"]
    repeats = {}
    rows = []
    for seed in train.SEEDS:
        initial, after, audit = read(seed, tests)
        trial_rows, _ = trial.evaluate(d, initial, after)
        for tag, v in trial_rows.items():
            np.testing.assert_allclose(
                v[[5, 8, 9]], np.array(ref["rows"][tag])[[5, 8, 9]], atol=1e-15, rtol=0
            )
        rows.append(trial_rows)
        repeats[seed] = {
            "weights": data.sha(train.output(seed)),
            "audit": audit,
            **summarize(trial_rows),
        }
    avg = summarize({k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]})
    wins = {
        k: sum(r["mean"][0] > r["mean"][METHODS.index(k)] for r in repeats.values())
        for k in METHODS[1:]
    }
    passed = avg["conditionPass"] and all(wins[k] >= 4 for k in FOCUS)
    return {
        "run": 3324,
        "methods": METHODS,
        "unique": counts,
        "seeds": train.SEEDS,
        "repeats": repeats,
        "average": avg,
        "orderWins": wins,
        "pass": passed,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
