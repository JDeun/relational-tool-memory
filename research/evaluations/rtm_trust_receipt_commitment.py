"""R1809. Bind model forecasts, registered contrasts, inputs, and scoring code."""

import json
from pathlib import Path

import numpy as np
import rtm_trust_cause_stop_commitment as prior
import rtm_trust_receipt_frozen as frozen
import torch

panel, score, sha = frozen.panel, frozen.score, frozen.sha
SEAL = panel.root / "rtm-autoresearch-1809-commitment.json"


def target(v):
    assert v in panel.VERSIONS
    return panel.root / f"rtm-autoresearch-{v}-receipt-outcomes.json.gz"


def paths():
    here = Path(__file__).resolve().parent
    modules = (
        "single",
        "single_checks",
        "head",
        "score",
        "tool",
        "tool_checks",
        "tool_score",
        "calibrate",
        "calibrate_checks",
        "calibrate_score",
        "objective",
        "objective_checks",
        "objective_score",
        "domains",
        "holdout",
        "frozen",
        "commitment",
        "holdout_trial",
        "holdout_trial_checks",
        "ceiling",
        "ceiling_checks",
    )
    files = [p for p in prior.paths() if p.suffix == ".py"]
    files.extend(here / ("rtm_trust_receipt_" + m + ".py") for m in modules)
    files.extend(
        [
            frozen.head.PATH,
            frozen.trial.PATH,
            score.transfer.PATH,
            panel.PATH,
            panel.OBS,
            frozen.PATH,
        ]
    )
    assert len({p.name for p in files}) == len(files)
    return files


def verify(f, doc, steps, z, q):
    assert tuple(f["names"]) == score.NAMES and tuple(f["rates"]) == score.tool.RATES
    assert tuple(f["weights"]) == (score.tool.LOCK, frozen.LOCK, score.EXTRA)
    assert str(f["archive"]) == panel.digest(doc) and str(f["inputs"]) == sha(
        panel.PATH
    )
    np.testing.assert_array_equal(f["steps"], steps)
    np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
    assert (
        f["checks"].shape == (2, 5)
        and abs(f["checks"][:, :2]).max() <= 1e-8
        and abs(f["checks"][:, 2:]).max() <= 1e-10
    )
    p = f["pred"]
    assert p.shape == (3, len(score.NAMES), 2, 256, 7) and 0 <= p.min() <= p.max() <= 1
    assert 0 <= f["prob"].min() <= f["prob"].max() <= 1
    base, err = score.tool.forecast(z, q, f["prob"])
    np.testing.assert_array_equal(err, f["bayes"])
    np.testing.assert_array_equal(p[:, : len(score.tool.NAMES)], base)
    np.testing.assert_array_equal(f["reference"], frozen.references(base))
    rest = p[:, len(score.tool.NAMES) :]
    score.check(
        {"held": z, "heldWeight": q},
        {
            "held": rest,
            "heldOffset": f["offset"],
            **{k + "W": w.numpy() for k, w in frozen.weights()[1].items()},
        },
        "held",
        base,
    )
    return p, f["reference"]


def load(create=False):
    doc, steps, z, q = frozen.inputs()
    if create:
        # At replay, file hashes bind the archive and prior digest validated at creation.
        prior_ids = panel.history()
        assert (
            len(prior_ids) == doc["priorCount"]
            and panel.digest(sorted(prior_ids)) == doc["prior"]
        )
        assert all(
            prior_ids.isdisjoint(panel.prev.panel.attempts(t)) for t in doc["entries"]
        )
    with np.load(frozen.PATH, allow_pickle=False) as f:
        p, extra = verify(f, doc, steps, z, q)
    record = {
        "run": 1809,
        "files": {path.name: sha(path) for path in paths()},
        "attempts": doc["ids"],
        "archive": panel.digest(doc),
        "prior": doc["prior"],
        "priorCount": doc["priorCount"],
        "primary": "internal",
        "rates": list(score.tool.RATES),
        "primaryRate": 0.1,
        "replicationRate": 0.01,
        "reference": "base_weight",
        "names": list(score.NAMES),
        "extraLabels": list(score.transfer.NAMES),
        "eventsPerMatchedPanel": 448,
        "minimumGain": 0.0005,
    }
    if create:
        assert not any(target(v).exists() for v in panel.VERSIONS)
        with SEAL.open("x") as f:
            json.dump(record, f, sort_keys=True, indent=2)
            f.write("\n")
    assert json.loads(SEAL.read_text()) == record
    return doc["entries"], panel.digest(record), steps, p, extra


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(create=not SEAL.exists())[1])
