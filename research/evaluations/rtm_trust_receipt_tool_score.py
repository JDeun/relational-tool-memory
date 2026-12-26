"""R1795. Score published tool forecasts on paired deliveries of existing outcomes."""

import json
import sys

import numpy as np
import rtm_age_panel_trial as old
import rtm_trust_cause_reply_trial as new
import rtm_trust_receipt_score as grade
import rtm_trust_receipt_tool as tool
import torch

data = tool.data
REFS = {
    "old": (1044, "6ae69ad9484339078da6ce6e1333b0a983e1d2f55492e5503f14f571b376584f"),
    "new": (1725, "0133d66b4ed76275b923b41c8f271f7ae2506b6c0ab30a73f32b1bbe909d898b"),
}


def targets(key, f):
    run, digest = REFS[key]
    path = data.root / f"rtm-autoresearch-{run}-trial.json"
    assert data.seal.sha(path) == digest
    read = data.b.fresh.read
    ref = json.loads(path.read_text())
    if key == "old":
        entries = read(data.panel.PATH)["entries"]
        items = [entries[str(v)] for v in data.panel.VERSIONS]
        records = ref["outcomes"]
    else:
        items = read(new.panel.OBS)["entries"]
        records = ref["source"]
    ids = [a for item in items for a in data.panel.attempts(item)]
    assert len(set(ids)) == len(ids) == 16384
    assert data.seal.digest(sorted(ids)) == f["sources"][tool.KEYS.index(key)]
    matched = np.array([item["matched"] for item in items], bool).ravel()
    np.testing.assert_array_equal(matched, f[key + "Matched"])
    ys = []
    for item in items:
        v = item["version"]
        path = (old if key == "old" else new).seal.target(v)
        arc = read(path)
        assert records[str(v)] == {
            "sha256": data.seal.sha(path),
            "publication": arc["publication"],
        }
        pair = (
            old.decode(v, item, arc, ref["commitment"])
            if key == "old"
            else new.decode(item, arc, ref["seal"])
        )
        ys.append(pair[0])
    y = np.concatenate(ys)
    steps = f[key + "Steps"]
    assert y.shape == (256, 64) and np.isin(y, [0, 1]).all()
    assert (
        steps.shape == (256, 7)
        and (np.diff(steps, axis=-1) > 0).all()
        and 0 <= steps.min() <= steps.max() < 64
    )
    return np.take_along_axis(y, steps, axis=1), matched


def loss(p, y, e):
    assert p.shape == (2, *y.shape) and 0 <= e <= 1
    return ((1 - e) * (p[0] - y) ** 2 + e * (p[1] - y) ** 2).mean(-1)


def panel(pred, y, e, valid, counts):
    assert valid.shape == (128,) and (valid.reshape(4, 2, 16).sum(-1) == 8).all()
    costs = {k: loss(p, y, e) for k, p in zip(tool.NAMES, pred, strict=True)}
    rows = {
        k: {"brier": float(v[valid].mean()), "mismatchBrier": float(v[~valid].mean())}
        for k, v in costs.items()
    }
    vs = {
        k: grade.compare((v - costs["internal"])[valid], counts)
        for k, v in costs.items()
        if k != "internal"
    }
    mismatch = float((costs["weight"] - costs["internal"])[~valid].mean())
    return {
        "rows": rows,
        "vs": vs,
        "mismatchVsWeight": mismatch,
        "pass": all(v["better"] for v in vs.values()) and mismatch >= 0,
    }


def report(lock):
    assert data.seal.sha(tool.PATH) == lock
    counts = grade.score.draws()
    expected = tool.prepare()
    results = {}
    with (
        np.load(data.PATH, allow_pickle=False) as f,
        np.load(tool.PATH, allow_pickle=False) as g,
    ):
        for k, v in expected.items():
            np.testing.assert_array_equal(g[k], v)
        for key in tool.KEYS:
            y, matched = targets(key, f)
            predictions = g[key]
            for part, start in (("usual", 0), ("shifted", 128)):
                sl = slice(start, start + 128)
                results[key + "_" + part] = {
                    str(e): panel(p[:, :, sl], y[sl], e, matched[sl], counts)
                    for p, e in zip(predictions, tool.RATES, strict=True)
                }
    return {
        "run": 1795,
        "source": lock,
        "targets": REFS,
        "newTargets": 0,
        "exploratory": True,
        "primaryRate": 0.1,
        "eventsPerMatchedPanel": 448,
        "panels": results,
        "beatsUseAt10": all(
            v["0.1"]["vs"]["use"]["gain"] > 0 for v in results.values()
        ),
        "pass": all(p["pass"] for v in results.values() for p in v.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), allow_nan=False, sort_keys=True, indent=2))
