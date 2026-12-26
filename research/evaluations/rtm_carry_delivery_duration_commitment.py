"""R1982. Verify the entire decision and prediction archive before issuing any target."""

import json
from pathlib import Path

import numpy as np
import rtm_carry_delivery_duration_frozen as frozen
import rtm_carry_delivery_revision_frozen as revision
import rtm_carry_delivery_timing_commitment as parent
import torch

source = frozen.source
panel = source.panel
sha = source.sha
VERSIONS = panel.fresh.VERSIONS
NAMES = frozen.NAMES
SEAL = panel.PATH.with_name("rtm-autoresearch-1982-commitment.json")


def target(v):
    assert v in VERSIONS
    return SEAL.with_name(f"rtm-autoresearch-{v}-duration-outcomes.json.gz")


def paths():
    here = Path(__file__).resolve().parent
    files = {p for p in parent.paths() if p.suffix == ".py"}
    files.update(
        here / ("rtm_carry_delivery_" + name + ".py")
        for name in (
            "center",
            "center_policy",
            "center_score",
            "advantage_range",
            "advantage_direction",
            "stopping_range",
            "attribution",
            "paired",
            "paired_score",
            "paired_bound",
            "contrast_policy",
            "contrast_score",
            "duration",
            "duration_policy",
            "duration_score",
            "duration_domains",
            "duration_panel",
            "duration_features",
            "duration_frozen",
            "duration_commitment",
            "duration_trial",
            "duration_trial_checks",
            "duration_difference",
            "duration_difference_checks",
            "propagation",
            "revision_frozen",
            "revision_trial",
            "revision_trial_checks",
        )
    )
    files.update(
        [
            revision.PATH,
            panel.PATH,
            source.PATH,
            frozen.PATH,
            frozen.TIMES,
            *frozen.WEIGHTS,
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
        and raw["priorCount"] == 225536
    )
    for item in items:
        assert len(item["checks"]) == 32 and all(
            len(row) == 8 for row in item["checks"]
        )
        assert np.asarray(item["matched"]).reshape(2, 16).sum(axis=1).tolist() == [8, 8]
        assert all(len(item["data"]["groups"][str(v)]) == 16 for v in (795, 796))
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
    frozen.verify_weights()
    assert tuple(sel["weights"]) == tuple(frozen.WEIGHTS.values())
    assert tuple(sel["names"]) == NAMES and len(set(NAMES)) == 52
    assert tuple(sel["readouts"]) == frozen.SCORE_NAMES
    np.testing.assert_array_equal(sel["ordinary"], [6, 0])
    assert sel["checks"].shape == (5, 6) and np.max(abs(sel["checks"])) < 1e-8
    scores = sel["scores"]
    assert scores.shape == (30, 256, 254) and np.isfinite(scores).all()
    decisions = frozen.decide(torch.from_numpy(doc["x"]), scores, doc["decisions"])
    np.testing.assert_array_equal(decisions, sel["decisions"])
    assert (
        sha(revision.PATH)
        == "97ff4c4cb778aa00b9fc5f3b36df35089cd650e238c340af3415ee975ddd8589"
    )
    extra, *_ = revision.prepare()
    revision.verify(extra)
    np.testing.assert_array_equal(
        extra["decisions"], decisions[:, :, NAMES.index("adaptive")]
    )
    forecast = frozen.digests(doc, decisions)
    assert forecast == str(sel["forecasts"])
    record = {
        "run": 1982,
        "files": {p.name: sha(p) for p in paths()},
        "attempts": raw["ids"],
        "prior": raw["prior"],
        "priorCount": raw["priorCount"],
        "forecasts": forecast,
        "revisionForecasts": str(extra["forecasts"]),
        "primary": NAMES[0],
        "names": list(NAMES),
        "cases": list(source.study.trial.CASES),
        "minimumGain": 0.0005,
        "draws": 50000,
        "seeds": [198301, 198302],
        "secondary": ["contrast_internal", "adaptive"],
        "objectiveContrast": ["direct", "mlp"],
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
