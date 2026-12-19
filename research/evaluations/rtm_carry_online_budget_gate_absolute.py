"""R5136. Independently reconstruct absolute Brier scores and check R5124 decisions."""

import gzip
import json

import numpy as np
import rtm_carry_online_budget_joint_results as check

PRIMARY = "5124-wait-trial.json"
COMMIT = "5119-wait-commitment.json"
TOL = 1e-14


def levels(trial, locked):
    ids = set()
    panels = []
    for i in range(4):
        obs = f"{5089 + i}-observations.json.gz"
        pred = f"{5101 + i}-wait-scores.npz"
        for file in (obs, pred):
            assert check.sha(file) == locked["files"][str(check.path(file))]
        with gzip.open(check.path(obs)) as f:
            item = json.load(f)
        values = []
        for entry in item["entries"]:
            v = str(entry["version"])
            name = v + "-wait-outcomes.json.gz"
            assert check.sha(name) == trial["sources"][v]
            with gzip.open(check.path(name)) as f:
                results = json.load(f)
            assert (
                results["publication"] == trial["publication"]
                and results["seal"] == trial["seal"]
            )
            for run in ("795", "796"):
                for group in entry["data"]["groups"][run]:
                    packets = results["outcomes"][run][group["meta"]["name"]]
                    y = []
                    for p, row in zip(packets, group["rows"], strict=True):
                        r = p["receipt"]
                        assert (
                            r["attempt"] == row["query"]["attempt"]
                            and r["attempt"] not in ids
                        )
                        ids.add(r["attempt"])
                        y.append(r["outcome"])
                    values.append(y)
        labels = np.asarray(values)
        assert labels.shape == (256, 64) and np.isin(labels, [0, 1]).all()
        with np.load(check.path(pred)) as z:
            x = z["one"]
        assert x.shape == (2, 256, 9, 64) and x.min() >= 0 and x.max() <= 1
        error = (x - labels[:, None]) ** 2
        # One unflipped path and eight sampled fault paths, including no extra check.
        loss = (error[:, :, 0] + error[:, :, 1:].mean(2)) / 2
        ref = np.einsum("thpr,p->thr", error, [0.5] + [1 / 16] * 8)
        np.testing.assert_allclose(ref, loss, atol=1e-14, rtol=0)
        panels.append(
            {
                f"{env}/{s}": float(part.mean())
                for t, s in enumerate(locked["schedules"])
                for env, part in zip(
                    ("usual", "shifted"), np.split(loss[t], 2), strict=True
                )
            }
        )
    assert len(ids) == 65536
    return np.array([[p[k] for k in check.CONDITIONS] for p in panels])


def report():
    trial, locked = check.read(PRIMARY), check.read(COMMIT)
    assert trial["run"] == 5124 and locked["run"] == 5119
    assert trial["registration"] == locked["registration"] and trial["seeds"] == locked[
        "seeds"
    ] == [512401, 512402]
    assert trial["draws"] == locked["draws"] == 20000 and len(trial["tests"]) == 204
    assert trial["candidates"] == locked["candidates"] == check.ARMS
    names = trial["methods"]
    assert (
        names == locked["methods"]
        and names[0] == "internal"
        and len(set(names)) == len(names) == 18
    )
    keys = sorted(trial["means"])
    assert len(keys) == 24
    all_ix = [keys.index(k + "/all") for k in check.CONDITIONS]
    guard = [i for i in range(24) if i not in all_ix]
    base = levels(trial, locked)
    assert base.shape == (4, 4) and base.min() > 0
    gain = np.array([[p["rows"][k]["means"] for k in keys] for p in trial["panels"]])
    assert gain.shape == (4, 24, 3, 18) and not gain[..., names.index("first")].any()
    means = gain.mean(0)
    np.testing.assert_array_equal(means, [trial["means"][k]["means"] for k in keys])
    result = {}
    for j, arm in enumerate(check.ARMS):
        x = means[all_ix, j]
        losses = (means[guard, j] < -TOL).sum(0)
        worst = np.maximum(0, -means[guard, j].min(0))
        positive = []
        for i, key in enumerate(check.CONDITIONS):
            for m, mode in enumerate(names[1:], 1):
                k = f"{key}/{arm}/{mode}"
                test = trial["tests"][k]
                assert abs(test["mean"] - (x[i, 0] - x[i, m])) < TOL
                if test["lower"] is None:
                    assert trial["critical"] is None
                else:
                    assert (
                        abs(
                            test["mean"]
                            - trial["critical"] * test["se"]
                            - test["lower"]
                        )
                        < TOL
                    )
                    if test["lower"] > 0:
                        positive.append(k)
        dec = trial["decisions"][arm]
        assert (
            len(positive) == dec["positive"]
            and bool(len(positive) == 68 and losses[0] == 0) == dec["pass"]
        )
        np.testing.assert_array_equal(losses, dec["losses"])
        np.testing.assert_array_equal(worst, dec["worst"])
        assert (
            bool(worst[0] < worst[names.index("immediate")] - TOL)
            == dec["lowerWorstThanImmediate"]
        )
        records = {}
        for m, method in enumerate(names):
            if m:
                assert int((x[:, 0] > x[:, m] + TOL).sum()) == dec["wins"][method]
            err = base - gain[:, all_ix, j, m]
            assert err.min() > 0 and err.max() <= 1
            records[method] = {
                "absolute": float(err.mean()),
                "byCondition": err.mean(0).tolist(),
                "relativeReductionPercent": float(100 * x[:, m].mean() / base.mean()),
            }
        result[arm] = {
            "methods": records,
            "positive": positive,
            "losses": [keys[i] for i in guard if means[i, j, 0] < -TOL],
        }
    return {
        "run": 5136,
        "source": check.sha(PRIMARY),
        "commitment": check.sha(COMMIT),
        "first": float(base.mean()),
        "base": base.tolist(),
        "conditions": check.CONDITIONS,
        "results": result,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
