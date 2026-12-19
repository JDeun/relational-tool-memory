"""R886–889 supplemental replay. Score published forecasts and report CPU refit drift separately."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import rtm_pair_blind_score as primary
import torch

trial, b = primary.trial, primary.b


def outcomes(s, key):
    ids, labels, novel, hashes = [], [], [], {}
    for v in trial.inputs.VERSIONS:
        path = trial.outcome_path(v)
        hashes[str(v)] = b.decoder.sha256_file(path)
        arc = b.fresh.read(path)
        assert arc["run"] == v and arc["seal"] == key
        entry = s["entries"][str(v)]
        with trial.blind.active(v):
            y = trial.signed.study.run.outcomes(arc | {"sealed": entry})
        assert y.shape == (32, 64) and np.isin(y, [0, 1]).all()
        labels.append(y[:, :8])
        novel.extend(entry["data"]["novel"])
        ids.extend(p["receipt"]["attempt"] for rows in arc["outcomes"].values() for p in rows)
    assert len(ids) == len(set(ids)) == 8192 and trial.digest(sorted(ids)) == s["fresh"]
    return np.concatenate(labels), np.asarray(novel, bool), hashes


def run(path):
    s, key = trial.published()
    assert s["frozen"] == trial.inputs.frozen()
    trial.verify_data(s)
    assert all(p["inputs"] == trial.digest({"sets": s["sets"], "frozen": s["frozen"]}) for p in s["models"].values())
    assert s["policies"] == trial.policy(s["sets"], s["direct"], s["models"])
    obs = trial.observations(s)
    np.testing.assert_array_equal(obs["checked"], np.where(obs["truth"][:, None], obs["use"], obs["drop"]))
    x = np.asarray([r["x"] for r in s["sets"]]).reshape(128, 8, 16)
    _, off, on, base = trial.choice.decode(x)
    for a, expected in ((off, obs["drop"]), (on, obs["use"]), (base.ravel(), s["direct"]["base"])):
        np.testing.assert_allclose(a, expected, atol=1e-12, rtol=0)
    fitted = trial.direct(s["sets"])
    weights = trial.policy(s["sets"], fitted, s["models"])
    y, novel, hashes = outcomes(s, key)
    drift = {}
    for k, pred in fitted.items():
        fixed = np.asarray(s["direct"][k])
        delta = np.abs(fixed - pred)
        assert delta.shape == (1024,) and np.isfinite(delta).all()
        drift[k] = {
            "maxAbs": float(delta.max()),
            "aboveOriginalTolerance": np.where(delta > 1e-7)[0].tolist(),
            "brierDelta": float(((pred - y.ravel()) ** 2 - (fixed - y.ravel()) ** 2).mean()),
            "changedWeights": int(np.count_nonzero(np.asarray(weights[k]) != s["policies"][k])) if k in weights else None,
        }
    refit = s | {"direct": fitted, "policies": weights}
    alt = primary.internal(refit, y, novel)
    alt_action = primary.action(refit, obs, y, novel)
    audit = {
        "commitment": key,
        "system": platform.system(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "tolerance": 1e-7,
        "refitWithinTolerance": all(not d["aboveOriginalTolerance"] for d in drift.values()),
        "refit": drift,
        "refitInternalPass": {m: r["pass"] for m, r in alt["models"].items()},
        "refitSelectionPass": {m: r["pass"] for m, r in alt_action["models"].items()},
        "refitValuePass": alt_action["directValue"]["pass"],
    }

    path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    return {
        "runs": list(trial.inputs.VERSIONS),
        "newTargets": y.shape[0] * 64,
        "uniqueTargets": 37120 + y.shape[0] * 64,
        "primaryTargets": y.size,
        "commitment": key,
        "outcomes": hashes,
        "realReceipt": primary.receipts(obs, y, novel),
        "simulatedSelection": primary.action(s, obs, y, novel),
        "simulatedForecast": primary.internal(s, y, novel),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    torch.set_num_threads(1)
    b.decoder.print_report(run(parser.parse_args().audit))
