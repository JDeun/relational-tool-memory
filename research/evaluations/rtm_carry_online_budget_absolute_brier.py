"""Post hoc absolute Brier scores using all paths, including unassigned requests."""

import gzip
import json

import numpy as np
import rtm_carry_online_budget_joint_results as check


def baselines(trial):
    blocks = []
    locked = check.read("4912-odds-commitment.json")
    assert check.sha("4912-odds-commitment.json") == check.PRIMARY
    weights = np.array([0.5] + [1 / 16] * 8)
    assert weights.sum() == 1
    ids = set()
    for i in range(4):
        obs = f"{4886 + i}-observations.json.gz"
        pred = f"{4898 + i}-odds-scores.npz"
        for file in (obs, pred):
            assert check.sha(file) == locked["files"][str(check.path(file))]
        with gzip.open(check.path(obs)) as f:
            panel = json.load(f)
        values = []
        for item in panel["entries"]:
            v = str(item["version"])
            name = v + "-odds-outcomes.json.gz"
            assert check.sha(name) == trial["sources"][v]
            with gzip.open(check.path(name)) as f:
                arc = json.load(f)
            assert arc["publication"] == check.HEAD and arc["seal"] == trial["seal"]
            for run in ("795", "796"):
                for group in item["data"]["groups"][run]:
                    packets = arc["outcomes"][run][group["meta"]["name"]]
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
        y = np.array(values)
        assert y.shape == (256, 64) and np.isin(y, [0, 1]).all()
        with np.load(check.path(pred)) as z:
            p = z["one"]
        assert p.shape == (2, 256, 9, 64)
        diff = p - y[:, None, :]
        loss = np.einsum("thpr,p->thr", diff**2, weights)
        ref = sum(w * diff[:, :, j] ** 2 for j, w in enumerate(weights))
        np.testing.assert_allclose(loss, ref, rtol=0, atol=1e-14)
        result = {}
        for t, schedule in enumerate(locked["schedules"]):
            for env, block in zip(
                ("usual", "shifted"), np.split(loss[t], 2), strict=True
            ):
                result[f"{env}/{schedule}"] = float(block.mean())
        blocks.append(result)
    assert len(ids) == 65536
    return blocks


def report():
    a = check.read("4920-odds-trial.json")
    b = check.read("4955-correction-trial.json")
    assert b["primary"] == check.sha("4920-odds-trial.json")
    panels = baselines(a)
    keys = check.CONDITIONS
    base = np.array([[p[k] for k in keys] for p in panels])
    assert base.shape == (4, 4) and base.min() > 0
    stats = {}
    for report in (a, b):
        cases = {}
        for i, name in enumerate(check.ARMS):
            table = {}
            for j, method in enumerate(report["methods"]):
                gains = np.array(
                    [
                        [v["rows"][f"{k}/all"]["means"][i][j] for k in keys]
                        for v in report["panels"]
                    ]
                )
                err = base - gains
                assert err.min() > 0 and err.max() <= 1
                table[method] = {
                    "absolute": float(err.mean()),
                    "byCondition": err.mean(0).tolist(),
                    "relativeReductionPercent": float(100 * gains.mean() / base.mean()),
                }
            assert table["first"]["absolute"] == base.mean()
            cases[name] = table
        stats[str(report["run"])] = cases
    return {
        "publication": check.HEAD,
        "conditions": keys,
        "first": float(base.mean()),
        "firstByPanel": panels,
        "levels": stats,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
