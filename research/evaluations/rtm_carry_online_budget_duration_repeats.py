"""Repeat sensitivity and control comparisons on the disclosed R4540 archive."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("research/results")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def report():
    source = ROOT / "rtm-autoresearch-4968-duration-score.json"
    archive = ROOT / "rtm-autoresearch-4962-fault-gate.json"
    checks = ROOT / "rtm-autoresearch-4968-duration-checks.json"
    assert (
        sha(archive)
        == "27c24fc247b0fc8d7f9961d22bc91916ab63baeedfcb5fe602d9aa8b2931d035"
    )
    assert (
        sha(checks)
        == "bebb0fc1a5605e88cc63268e9ef9518f56f6e2f79efea87706fe912920d6157e"
    )
    d = json.loads(source.read_text())
    old = json.loads(archive.read_text())
    audit = json.loads(checks.read_text())
    assert d["arms"] == old["arms"] and d["methods"] == old["methods"]
    assert d["rules"] == [
        "ignore",
        "always",
        "agree",
        "other",
        "correct",
        "correctAgree",
        "correctOther",
    ]
    assert d["methods"] == ["internal", "direct", "relationOff", "linearized", "F"]
    assert [v["hash"] for v in audit["data"]] == [s["duration"] for s in d["panels"]]
    keys = sorted(d["means"])
    main = np.array([k.endswith("/all") for k in keys])
    assert len(main) == 24 and sum(main) == 4
    x = np.array([[v["rows"][k]["gain"] for k in keys] for v in d["panels"]])
    y = np.array([[v["rows"][k]["gain"] for k in keys] for v in old["panels"]])
    assert x.shape == y.shape == (4, 24, 3, 5, 7)
    np.testing.assert_array_equal(x.mean(0), [d["means"][k]["gain"] for k in keys])
    check = 0.0
    for j in (1, 4):
        check = max(
            check,
            float(abs(x[..., j] - y[..., j]).max()),
            float(abs(x[..., j] - x[..., j + 1] - x[..., j + 2]).max()),
        )
    assert check < 1e-14
    results = {}
    for a, arm in enumerate(d["arms"]):
        records = {}
        for j in (2, 5):
            # Select the condition axis before scalar indexing. Both axes have size four.
            rows = x[:, main][:, :, a, :, j]
            controls = np.array(
                [d["means"][k]["gain"][a] for k in keys if k.endswith("/all")]
            )
            np.testing.assert_array_equal(rows.mean(0), controls[..., j])
            for b, raw in enumerate(d["panels"]):
                expected = np.array(
                    [raw["rows"][k]["gain"][a] for k in keys if k.endswith("/all")]
                )
                np.testing.assert_array_equal(rows[b], expected[..., j])
            diff = rows[:, :, 0] - x[:, main][:, :, a, 0, j - 1]
            np.testing.assert_allclose(
                diff.mean(0),
                controls[:, 0, j] - controls[:, 0, j - 1],
                rtol=0,
                atol=1e-14,
            )
            omit = np.stack([np.delete(diff, i, axis=0).mean() for i in range(4)])
            np.testing.assert_allclose(
                omit * 3 + diff.mean(1), 4 * diff.mean(), rtol=0, atol=1e-14
            )
            lead = (rows[:, :, :1] - rows[:, :, 1:]).mean(0)

            def losses(t, a=a):
                return [
                    k
                    for k, v in zip(keys, x[:, :, a, 0, t].mean(0), strict=True)
                    if not k.endswith("/all") and v < 0
                ]

            records[d["rules"][j]] = {
                "previous": float(x[:, main][:, :, a, 0, j - 1].mean()),
                "previousLosses": losses(j - 1),
                "means": rows.mean((0, 1)).tolist(),
                "losses": losses(j),
                "lead": lead.tolist(),
                "wins": (lead > 0).sum(0).tolist(),
                "jointWins": int((lead[:, :2] > 0).all(1).sum()),
                "increments": diff.mean(1).tolist(),
                "omit": omit.tolist(),
                "fault": [
                    [
                        float(x[:, keys.index(env + "/fourth/fault"), a, 0, n].mean())
                        for n in (j - 1, j)
                    ]
                    for env in ("shifted", "usual")
                ],
            }
        results[arm] = records
    return {
        "run": 4968,
        "source": sha(source),
        "methods": d["methods"],
        "controls": d["methods"][1:],
        "conditions": [k for k in keys if k.endswith("/all")],
        "maxError": check,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
