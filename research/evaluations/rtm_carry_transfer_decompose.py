"""R2062. Decompose latest-bit sensitivity and measure deletion stability."""

import json

import numpy as np
import rtm_carry_transfer_twins_trial as test
import torch

seal = test.seal
PRED = "ca46adedc4dba289979f5c7ca77a78570ade552d8cb3365b84816bb19c3b21f5"
REF = "474b6651cfab0f20cfea89e0a8d7ac14a7760d750426837df274ae157b5dd3bf"


def terms(normal, flipped, y):
    a, b = normal
    u, v = flipped
    c, d = a - b, u - v
    m, n = (a + b) / 2, (u + v) / 2
    result = (b - y) ** 2 - (a - y) ** 2 - ((v - y) ** 2 - (u - y) ** 2)
    change = 2 * (c - d) * (y - (m + n) / 2)
    mid = -(c + d) * (m - n)
    np.testing.assert_allclose(result, change + mid, atol=1e-14, rtol=0)
    return np.stack([result, change, mid], axis=1)


def deletion(count, total):
    active = count > 0
    assert active.sum() > 1
    a = (total.sum() - total[active]) / (count.sum() - count[active])
    return [float(a.min()), float(a.max())]


def summarize(h, components, draws):
    n = np.bincount(h, minlength=128)
    v = np.stack([np.bincount(h, c, minlength=128) for c in components.T], axis=1)
    d = draws @ n
    assert d.min() > 0
    samples = (draws @ v) / d[:, None]
    active = n > 0
    t = v[:, 0]
    return {
        "average": components.mean(0).tolist(),
        "bounds": np.quantile(samples, [0.025, 0.975], axis=0).T.tolist(),
        "equalHistory": float((t[active] / n[active]).mean()),
        "leaveHistory": deletion(n, t),
        "leaveFamily": deletion(n.reshape(4, 32).sum(1), t.reshape(4, 32).sum(1)),
    }, samples


def report():
    prior = seal.SEAL.with_name("rtm-autoresearch-2061-twins-trial.json")
    assert seal.sha(prior) == REF and seal.sha(test.model.PATH) == PRED
    assert seal.sha(test.twins.PATH) == test.LOCK
    ref = json.loads(prior.read_text())
    with np.load(test.model.PATH) as f:
        pred = f["forecast"][:, 1:3]
    with np.load(test.twins.PATH) as f:
        pairs = f["pairs"]
    assert (
        seal.sha(test.study.previous.panel.PATH)
        == "d0ff3f2ec68c6a1668f16cf3c813114f6b2462f1b14fd07709909ba0edbc8e99"
    )
    raw = test.study.previous.panel.b.fresh.read(test.study.previous.panel.PATH)
    source = seal.SEAL.with_name("rtm-autoresearch-2048-surrogate-transfer.json")
    assert seal.sha(source) == test.study.OLD
    entries = json.loads(source.read_text())["sources"]
    values = []
    for item in raw["entries"]:
        path = seal.target(item["version"])
        assert seal.sha(path) == entries[str(item["version"])]["sha256"]
        values.append(
            test.study.previous.decode(
                item, test.study.previous.panel.b.fresh.read(path), test.study.KEY
            )[0]
        )
    y = np.concatenate(values)
    result = {}
    for p, k in zip(pred, test.model.basis.SIZES, strict=True):
        rows = result[k] = {}
        boot = []
        for j, name in enumerate(("usual", "shifted")):
            h, t, _, _, i, z, _, _ = pairs[pairs[:, 0] // 128 == j].T
            a = terms(p[:, h, i, t], p[:, h, z, t], y[h, t])
            draws = test.study.previous.old.draws(seal.SEEDS[j])
            rows[name], s = summarize(h % 128, a, draws)
            boot.append(s)
            orig = ref["rows"][name][k]["difference"]
            np.testing.assert_allclose(
                rows[name]["average"][0], orig["mean"], atol=1e-14, rtol=0
            )
            np.testing.assert_allclose(
                rows[name]["bounds"][0], orig["bounds"], atol=1e-14, rtol=0
            )
        rows["contrast"] = {
            "average": (
                np.array(rows["usual"]["average"]) - rows["shifted"]["average"]
            ).tolist(),
            "bounds": np.quantile(boot[0] - boot[1], [0.025, 0.975], axis=0).T.tolist(),
        }
    usual = result["large"]["usual"]
    _, u, v = usual["average"]
    return {
        "run": 2062,
        "development": True,
        "newTargets": 0,
        "prior": REF,
        "columns": ["difference", "change", "midpoint"],
        "rows": result,
        "predictionMet": abs(u) > abs(v) and usual["leaveHistory"][1] < 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
