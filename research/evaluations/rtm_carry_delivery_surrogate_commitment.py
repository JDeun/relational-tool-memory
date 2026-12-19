"""R2046. Bind the prospective observations, forecasts, code and checkpoints."""

import json
from pathlib import Path

import numpy as np
import rtm_carry_delivery_duration_commitment as earlier
import rtm_carry_delivery_surrogate_frozen as frozen
import torch

features = frozen.features
panel = features.panel
sha = frozen.sha
VERSIONS = panel.fresh.VERSIONS
NAMES = frozen.NAMES
SEAL = panel.PATH.with_name("rtm-autoresearch-2046-commitment.json")
SEEDS = (204801, 204802)


def target(v):
    assert v in VERSIONS
    return SEAL.with_name(f"rtm-autoresearch-{v}-surrogate-outcomes.json.gz")


def paths():
    here = Path(__file__).resolve().parent
    files = {p for p in earlier.paths() if p.suffix == ".py"}
    modules = (
        "endpoint",
        "endpoint_checks",
        "endpoint_score",
        "reliability",
        "reliability_bound",
        "reliability_checks",
        "reliability_collapse",
        "reliability_collapse_checks",
        "reliability_collapse_trial",
        "reliability_consistency",
        "reliability_consistency_checks",
        "reliability_coverage",
        "reliability_coverage_checks",
        "reliability_drift",
        "reliability_drift_checks",
        "reliability_drift_trial",
        "reliability_policy",
        "reliability_policy_checks",
        "reliability_range",
        "reliability_range_checks",
        "reliability_regression",
        "reliability_residual",
        "reliability_residual_checks",
        "reliability_residual_trial",
        "reliability_retention",
        "reliability_retention_checks",
        "reliability_retention_trial",
        "reliability_reuse",
        "reliability_reuse_checks",
        "reliability_router",
        "reliability_symmetric",
        "reliability_symmetric_checks",
        "reliability_teacher",
        "reliability_teacher_checks",
        "reliability_teacher_trial",
        "reliability_trial",
        "replay_checks",
        "replay_data",
        "replay_difference",
        "replay_policy",
        "replay_ridge",
        "replay_ridge_checks",
        "replay_ridge_score",
        "replay_trial",
        "surrogate_commitment",
        "surrogate_domains",
        "surrogate_features",
        "surrogate_frozen",
        "surrogate_panel",
        "surrogate_trial",
        "surrogate_trial_checks",
        "withdrawal",
        "withdrawal_checks",
        "withdrawal_data",
        "withdrawal_policy",
        "withdrawal_range",
        "withdrawal_score",
        "withdrawal_status",
        "withdrawal_trial",
    )
    files.update(here / f"rtm_carry_delivery_{m}.py" for m in modules)
    files.update(
        (panel.PATH, features.PATH, frozen.PATH, frozen.TIMES, *frozen.WEIGHTS)
    )
    assert len({p.name for p in files}) == len(files)
    return sorted(files)


def load(create=False):
    raw = panel.b.fresh.read(panel.PATH)
    items = raw["entries"]
    assert tuple(e["version"] for e in items) == VERSIONS
    ids = [a for item in items for a in panel.prior.panel.attempts(item)]
    assert len(ids) == len(set(ids)) == 16384 and raw["ids"] == panel.digest(
        sorted(ids)
    )
    assert raw["priorCount"] == 241920 and raw["run"] == 2043
    if create:
        previous = panel.archive()
        assert len(previous) == raw["priorCount"] and previous.isdisjoint(ids)
        assert raw["prior"] == panel.digest(sorted(previous))
    for e in items:
        assert len(e["checks"]) == 32 and all(len(c) == 8 for c in e["checks"])
        np.testing.assert_array_equal(
            np.array(e["matched"]).reshape(2, 16).sum(1), [8, 8]
        )
    frozen.verify_weights()
    doc = frozen.read(features.PATH)
    out = frozen.read(frozen.PATH)
    assert str(doc["source"]) == sha(panel.PATH) and str(out["source"]) == sha(
        features.PATH
    )
    forecasts = frozen.validate(doc, out)
    assert forecasts.shape == (len(NAMES), 256, 17, 64)
    added, _, _ = features.audit(doc)
    record = {
        "run": 2046,
        "files": {p.name: sha(p) for p in paths()},
        "attempts": raw["ids"],
        "prior": raw["prior"],
        "priorCount": raw["priorCount"],
        "draws": 50000,
        "seeds": list(SEEDS),
        "names": list(NAMES),
        "primary": ["previous", "distilled"],
        "diagnosticMargin": 0.00005,
        "relativeLimit": 0.1,
        "secondary": "internal",
        "minimumGain": 0.0005,
        "sampling": 204401,
        "counts": out["count"].tolist(),
        "extraChecks": int(added.sum()),
    }
    if create:
        assert not any(target(v).exists() for v in VERSIONS)
        with SEAL.open("x") as f:
            json.dump(record, f, sort_keys=True, indent=2)
            f.write("\n")
    assert json.loads(SEAL.read_text()) == record
    return items, panel.digest(record), forecasts, added


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
