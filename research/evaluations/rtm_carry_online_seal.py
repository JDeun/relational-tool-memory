"""R2114. Commit prospective observations, both backbones, controls and analysis."""

import json
from pathlib import Path

import numpy as np
import rtm_carry_online_frozen as frozen
import rtm_carry_transfer_prospective_seal as prior
import torch

panel = frozen.inputs.panel
sha = frozen.sha
read = frozen.read
SEAL = panel.PATH.with_name("rtm-autoresearch-2114-commitment.json")
VERSIONS = panel.fresh.VERSIONS
SEEDS = (211501, 211502)


def paths():
    files = {p for p in prior.paths() if p.suffix == ".py"}
    here = Path(__file__).resolve().parent
    names = [
        "filter",
        "audit",
        "compact",
        "recovery",
        "recovery_score",
        "timeline",
        "tilt",
        "adapter",
        "adapter_score",
        "large",
        "scale",
        "scale_score",
        "bias",
        "conditional",
        "domains",
        "panel",
        "inputs",
        "read",
        "frozen",
        "seal",
        "trial",
        "trial_checks",
    ]
    files.update(here / f"rtm_carry_online_{k}.py" for k in names)
    files.update(
        (
            panel.PATH,
            read.INPUT,
            read.SMALL,
            read.LARGE,
            frozen.PATH,
            frozen.TRAIN,
            read.COND,
            read.model.WEIGHTS,
            panel.b.decoder.plan.WEIGHTS,
        )
    )
    assert len(files) == len({p.name for p in files})
    return sorted(files)


def target(v):
    assert v in VERSIONS
    return SEAL.with_name(f"rtm-autoresearch-{v}-online-outcomes.json.gz")


def load(create=False):
    for path in paths():
        assert path.is_file(), path
    raw = panel.b.fresh.read(panel.PATH)
    items = raw["entries"]
    assert raw["run"] == 2109 and raw["priorCount"] == 274688
    assert tuple(e["version"] for e in items) == VERSIONS
    ids = [a for e in items for a in panel.prior.panel.attempts(e)]
    assert len(ids) == len(set(ids)) == 16384 and raw["ids"] == panel.digest(
        sorted(ids)
    )
    if create:
        earlier = panel.archive()
        assert len(earlier) == 274688 and earlier.isdisjoint(ids)
        assert panel.digest(sorted(earlier)) == raw["prior"]
    for e in items:
        assert len(e["checks"]) == 32 and all(len(c) == 8 for c in e["checks"])
        np.testing.assert_array_equal(
            np.array(e["matched"]).reshape(2, 16).sum(1), [8, 8]
        )
    p = frozen.prepare(sha(read.SMALL), sha(read.LARGE))
    with np.load(frozen.PATH) as f:
        assert set(f.files) == set(p)
        for k, v in p.items():
            np.testing.assert_array_equal(f[k], v)
    record = {
        "run": 2114,
        "files": {q.name: sha(q) for q in paths()},
        "attempts": raw["ids"],
        "prior": raw["prior"],
        "priorCount": raw["priorCount"],
        "sampling": frozen.inputs.SEED,
        "seeds": list(SEEDS),
        "draws": 50000,
        "minimumHistories": 24,
        "names": list(frozen.NAMES),
        "primary": "recovered: off loss > 0.8B loss > training ordinal mean loss in both panels",
        "requiredLowerBound": 0,
        "secondary": "centered conditional writes",
        "minimumGain": 0.0005,
    }
    if create:
        assert not any(target(v).exists() for v in VERSIONS)
        with SEAL.open("x") as f:
            json.dump(record, f, sort_keys=True, allow_nan=False, indent=2)
            f.write("\n")
    assert json.loads(SEAL.read_text()) == record
    return items, panel.digest(record), p["forecast"]


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
