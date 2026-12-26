"""R1819. Compare the same projection for all paired readers."""

import json

import numpy as np
import rtm_trust_receipt_project_score as trial
import torch

study = trial.study
LOCK = "bd7e5f0c98bae25ef202f06902fe9234cb800645dd68cce613543d7ebe2b759e"
REF = "c9fdc278079250bc29f27085023f6ce20f6ef404b306aafc6f9a46e6032e276d"


def compare(p, y, matched, e, ref, counts):
    assert matched.shape == (128,) and (matched.reshape(4, 2, 16).sum(2) == 8).all()
    loss = {k: trial.source.loss(v, y, e) for k, v in zip(study.NAMES, p, strict=True)}
    result = {}
    for name, mask in (("matched", matched), ("mismatch", ~matched)):
        for k, v in loss.items():
            assert abs(v[mask].mean() - ref[k][name]["projected"]) < 1e-12
        result[name] = {
            k: trial.source.grade.compare((v - loss["internal"])[mask], counts)
            for k, v in loss.items()
            if k != "internal"
        }
    result["passesSubset"] = (
        all(v["better"] for v in result["matched"].values())
        and result["mismatch"]["off"]["gain"] >= 0
    )
    return result


def report():
    path = study.data.root / "rtm-autoresearch-1818-projection.json"
    assert study.data.seal.sha(path) == REF and study.data.seal.sha(study.PATH) == LOCK
    ref = json.loads(path.read_text())["panels"]
    counts = trial.source.grade.score.draws()
    panels = {}
    with np.load(study.PATH, allow_pickle=False) as f:
        for k, v in study.prepare().items():
            np.testing.assert_array_equal(f[k], v)
        for key, _, _, y, valid, _ in trial.prior.pools():
            pred = f[key]
            for phase, start in (("usual", 0), ("shifted", 128)):
                sl = slice(start, start + 128)
                name = key + "_" + phase
                panels[name] = {
                    str(e): compare(
                        p[:, :, sl], y[sl], valid[sl], e, ref[name][str(e)], counts
                    )
                    for e, p in zip(study.RATES, pred, strict=True)
                }
    return {
        "run": 1819,
        "source": LOCK,
        "reference": REF,
        "exploratory": True,
        "newTargets": 0,
        "panels": panels,
        "positiveAtTen": {
            k: sum(v["0.1"]["matched"][k]["gain"] > 0 for v in panels.values())
            for k in study.NAMES
            if k != "internal"
        },
        "passesSubset": all(
            v["passesSubset"] for p in panels.values() for v in p.values()
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
