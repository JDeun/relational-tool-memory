"""R1952. Verify the entire decision and prediction archive before issuing any target."""

import json
from pathlib import Path

import numpy as np
import rtm_carry_delivery_commitment as parent
import rtm_carry_delivery_timing_frozen as frozen
import torch

source = frozen.source
panel = source.panel
sha = source.sha
VERSIONS = panel.fresh.VERSIONS
NAMES = frozen.NAMES
SEAL = panel.PATH.with_name("rtm-autoresearch-1952-commitment.json")
ADV = "b3ac0a396f63894c209519e23f4c2a8e771417d9734cbb04708c8b3a9a5867e0"


def target(v):
    assert v in VERSIONS
    return SEAL.with_name(f"rtm-autoresearch-{v}-timing-outcomes.json.gz")


def paths():
    here = Path(__file__).resolve().parent
    files = {p for p in parent.paths() if p.suffix == ".py"}
    files.update(
        here / ("rtm_carry_delivery_" + name + ".py")
        for name in (
            "stopping",
            "stopping_bound",
            "stopping_data",
            "stopping_policy",
            "stopping_policy_score",
            "advantage",
            "advantage_policy",
            "advantage_score",
            "threshold",
            "threshold_score",
            "timing_domains",
            "timing_panel",
            "timing_features",
            "timing_frozen",
            "timing_commitment",
            "timing_trial",
            "timing_trial_checks",
        )
    )
    files.update(
        [
            panel.PATH,
            source.PATH,
            frozen.PATH,
            frozen.TIMES,
            frozen.model.PATH,
            frozen.policy.PATH,
            frozen.threshold.PATH,
        ]
    )
    assert len({p.name for p in files}) == len(files)
    return sorted(files)


def load(create=False):
    raw = panel.b.fresh.read(panel.PATH)
    items = raw["entries"]
    assert tuple(t["version"] for t in items) == VERSIONS
    ids = [a for item in items for a in panel.prior.panel.attempts(item)]
    assert (
        len(ids) == len(set(ids)) == 16384
        and panel.digest(sorted(ids)) == raw["ids"]
        and raw["priorCount"] == 209152
    )
    if create:
        earlier = panel.archive()
        assert (
            len(earlier) == raw["priorCount"]
            and panel.digest(sorted(earlier)) == raw["prior"]
            and earlier.isdisjoint(ids)
        )
    doc = frozen.read(source.PATH)
    sel = frozen.read(frozen.PATH)
    assert str(doc["source"]) == sha(panel.PATH) and str(sel["source"]) == sha(
        source.PATH
    )
    assert tuple(sel["weights"]) == (
        ADV,
        frozen.model.REFERENCE,
        frozen.previous.old.LOCK,
    )
    assert (
        sha(frozen.model.PATH),
        sha(frozen.policy.PATH),
        sha(frozen.threshold.PATH),
    ) == tuple(sel["weights"])
    assert tuple(sel["names"]) == NAMES and len(set(NAMES)) == 27
    np.testing.assert_array_equal(sel["ordinary"], [6, 0])
    assert sel["checks"].shape == (2, 6) and np.max(abs(sel["checks"])) < 1e-8
    scores = sel["scores"]
    assert scores.shape == (12, 256, 254) and np.isfinite(scores).all()
    decisions = frozen.decide(torch.from_numpy(doc["x"]), scores, doc["decisions"])
    np.testing.assert_array_equal(decisions, sel["decisions"])
    forecast = frozen.digests(doc, decisions)
    assert forecast == str(sel["forecasts"])
    record = {
        "run": 1952,
        "files": {p.name: sha(p) for p in paths()},
        "attempts": raw["ids"],
        "prior": raw["prior"],
        "priorCount": raw["priorCount"],
        "forecasts": forecast,
        "primary": NAMES[0],
        "names": list(NAMES),
        "cases": list(source.study.trial.CASES),
        "minimumGain": 0.0005,
        "draws": 50000,
        "seeds": [195301, 195302],
        "secondary": ["adaptive", "fixed4"],
    }
    if create:
        assert not any(target(v).exists() for v in VERSIONS)
        with SEAL.open("x") as f:
            json.dump(record, f, sort_keys=True, indent=2)
            f.write("\n")
    assert json.loads(SEAL.read_text()) == record
    return items, panel.digest(record), doc, decisions


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
