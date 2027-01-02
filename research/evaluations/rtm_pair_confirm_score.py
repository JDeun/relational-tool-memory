"""R848–851. Paired verification, calibration and frozen adapter comparisons."""

import numpy as np
import rtm_pair_confirm_trial as protocol
import torch

trial, b, study = protocol.trial, protocol.b, protocol.study
drift, pair = protocol.drift, protocol.pair


def model_score(s, name, y, novel):
    proof = s["models"][name]
    p = {k: np.array(v) for k, v in proof["predictions"].items()}
    loss = {k: (v - y.ravel()) ** 2 for k, v in p.items()}
    for arm in ("linear", "bilinear"):
        loss[arm] = (np.array(s["direct"][arm]) - y.ravel()) ** 2
    brier = {k: float(v.mean()) for k, v in loss.items()}
    gains = {k: brier[k] - brier["anchored"] for k in ("prior", "base", "linear", "bilinear", "removed")}
    blocks = (loss["bilinear"] - loss["anchored"]).reshape(4, 4, -1).mean(-1)
    bounds = pair.audit.bootstrap(blocks)
    unseen = float((loss["base"] - loss["anchored"]).reshape(y.shape)[novel].mean())
    ordinary = sum(x["cases"] for x in proof["ordinary"].values()) == 612 and all(
        x["maxLogitDelta"] == 0 for x in proof["ordinary"].values()
    )
    check = {k: proof[k] for k in ("restore", "withdraw", "remove")}
    for k, ref in (("removed", "base"), ("restored", "anchored"), ("retracted", "prior")):
        check[k] = float(np.abs(p[k] - p[ref]).max())
    status = (
        min(gains.values()) >= 0.001 and bounds[0] > 0 and unseen >= 0 and ordinary and max(check.values()) <= 1e-6
    )
    return {
        "brier": brier,
        "gain": gains,
        "bounds": bounds,
        "novelVsBase": unseen,
        "blocks": blocks.tolist(),
        "ordinary": ordinary,
        "maxDiff": check,
        "pass": status,
        "readSeconds": proof["readSeconds"],
        "peakBytes": proof["peakBytes"],
    }


def report():
    s, key = protocol.published()
    protocol.verify(s, b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS))
    arrays = []
    hashes = {}
    for v in trial.COHORTS:
        path = protocol.outcome_path(v)
        hashes[str(v)] = b.decoder.sha256_file(path)
        result = b.fresh.read(path)
        assert result["seal"] == key and result["run"] == v
        entry = s["entries"][str(v)]
        with trial.active(v):
            y = study.run.outcomes(result | {"sealed": entry})
        assert y.shape == (32, 64)
        arrays.append((entry["pairs"], y[:, :8], np.array(entry["data"]["novel"], bool)))
    pairs, y, novel = map(np.stack, zip(*arrays, strict=True))
    assert pairs.shape == (4, 2, 4, 32, 2, 2, 8) and y.size == 1024
    results = {k: pair.assess(pairs[:, i], y, novel, i) for i, k in enumerate(("mismatched", "matched"))}
    calibration = drift.cal.score(pairs, y, novel)
    adaptive = drift.evaluate(pairs, y, novel)
    declines = [r for r in calibration["rows"] if r["n"] == 64 and r["past"] == 0.05]
    assert len(declines) == 2
    degraded = all(row["vs"]["ignore"]["bounds"][1] < 0 for row in declines)
    models = {name: model_score(s, name, y, novel) for name in trial.MODELS}
    return {
        "runs": list(trial.COHORTS),
        "commitment": key,
        "newTargets": 8192,
        "primaryTargets": y.size,
        "outcomes": hashes,
        "primary": results,
        "primaryPass": all(r["pass"] for r in results.values()),
        "simulated": {
            "stable": calibration["stablePass"],
            "degradation": degraded,
            "calibration": calibration["rows"],
            "pooling": {k: v for k, v in adaptive.items() if k not in ("run", "heldTargets", "newTargets")},
        },
        "models": models,
        "internalPass": all(r["pass"] for r in models.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
