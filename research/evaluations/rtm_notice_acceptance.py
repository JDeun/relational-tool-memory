"""R811. Separate trust in source verification from present applicability."""

import numpy as np
import rtm_notice_verification as check
import torch


def fit(f, g, y, w):
    delta = g - f
    denom = float((w * delta**2).sum())
    num = float((w * delta * (y - f)).sum())
    return float(np.clip(num / denom, 0, 1)) if denom else 0.0


def fitted(f, g, y, w, swap):
    return {"common": fit(f, g, y, w), "original": fit(f, g, y, w * (~swap)), "swapped": fit(f, g, y, w * swap)}


def predict(f, g, swap, params, confirmed):
    if not confirmed:
        return f.copy()
    s = np.where(swap, params["swapped"], params["original"])
    return f + s * (g - f)


def build(version):
    run, x, y, novel, seal = check.direction.data(version)
    a, c, p, swap, labels, unseen = check.panel(run, x, y, novel)
    w = check.allocation(a, c, p)["value"][..., None]
    f = c + p * (a - c)
    g = np.where(swap[..., None], c, a)
    return (f, g, labels, w, swap[..., None]), unseen, seal


def evaluate(group, params):
    (f, g, y, w, swap), unseen, seal = group
    optimum = fitted(f, g, y, w, swap)
    revised = predict(f, g, swap, params, True)
    retracted = predict(f, g, swap, params, False)
    np.testing.assert_array_equal(retracted, f)
    np.testing.assert_array_equal(predict(retracted, g, swap, params, True), revised)
    estimates = {
        "none": f,
        "full": g,
        "common": f + params["common"] * (g - f),
        "candidate": revised,
        "inSample": predict(f, g, swap, optimum, True),
    }
    loss = {k: (1 - w) * (f - y) ** 2 + w * (v - y) ** 2 for k, v in estimates.items()}
    brier = {k: float(v.mean()) for k, v in loss.items()}
    assert brier["inSample"] <= min(brier.values()) + 1e-12
    gains = {k: v - brier["candidate"] for k, v in brier.items() if k != "candidate"}
    novel = float((loss["full"] - loss["candidate"])[unseen].mean())
    return {
        "source": seal,
        "trainedElsewhere": params,
        "inSample": optimum,
        "brier": brier,
        "gain": gains,
        "novelVsFull": novel,
        "maxGainVsFull": brier["full"] - brier["inSample"],
        "restored": True,
        "pass": gains["full"] >= 0.0005 and gains["none"] >= 0.001 and novel >= 0,
    }


def audit():
    import json

    ref = json.loads((check.direction.ROOT / "rtm-autoresearch-809-verification.json").read_bytes())
    groups = [build(v) for v in (803, 806)]
    items = {}
    for i, key in enumerate(("803", "806")):
        row = evaluate(groups[i], fitted(*groups[1 - i][0]))
        old = ref["data"][key]
        assert row["source"] == old["source"]
        for k, control in (("full", "value"), ("none", "none")):
            assert abs(row["brier"][k] - old["eight"]["brier"][control]) < 1e-12
        items[key] = row
    return {"run": 811, "newTargets": 0, "cohorts": items, "advance": all(r["pass"] for r in items.values())}


if __name__ == "__main__":
    torch.set_num_threads(1)
    check.direction.b.decoder.print_report(audit())
