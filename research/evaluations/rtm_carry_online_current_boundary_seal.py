"""R2737. Precommit observations, frozen forecasts and scoring before asking for outcomes."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_boundary_frozen as frozen
import rtm_carry_online_current_spread_seal as previous
import torch

read = frozen.read
panel = frozen.data.panel
sha = frozen.model.sha
REPO = previous.REPO
SEAL = panel.PATH.with_name("rtm-autoresearch-2737-boundary-commitment.json")
VERSIONS = panel.fresh.VERSIONS
SEEDS = (273901, 273902)
DRAWS = 20000
PROTECT = previous.PROTECT


def target(v):
    assert v in VERSIONS
    return SEAL.with_name(f"rtm-autoresearch-{v}-boundary-outcomes.json.gz")


def files():
    deps = {p for p in previous.paths() if p.suffix == ".py"}
    here = Path(__file__).resolve().parent
    for k in (
        "domains",
        "panel",
        "inputs",
        "responses",
        "read",
        "transfer",
        "frozen",
        "seal",
        "trial",
        "trial_checks",
        "regimes",
        "audit",
    ):
        deps.add(here / f"rtm_carry_online_current_boundary_{k}.py")
    deps.update(
        [
            panel.PATH,
            previous.SEAL,
            panel.earlier.PATH,
            frozen.data.PATH,
            frozen.source.PATH,
            read.PATH,
            frozen.PATH,
            *frozen.BACKBONES.values(),
            *frozen.earlier.REFERENCES.values(),
            frozen.source.WEIGHTS,
            read.alt.PATH,
            previous.frozen.PATH,
            frozen.regimes.PATH,
            panel.b.decoder.plan.WEIGHTS,
            *read.prior.APPROACHES.values(),
            read.prior.cal.PATH,
            read.prior.REFERENCE.PATHS["0.8B"],
            read.prior.alarm.anchor.WEIGHTS,
        ]
    )
    return {p.resolve() for p in deps}


def loaded():
    paths = set()
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name and name.endswith(".py"):
            p = Path(name).resolve()
            if (
                p.is_relative_to(REPO)
                and p.is_file()
                and not p.relative_to(REPO).parts[0].startswith(".")
            ):
                paths.add(p)
    return paths


def paths():
    result = [(REPO / rel).resolve() for rel in json.loads(SEAL.read_text())["files"]]
    assert all(p.is_relative_to(REPO) and p.is_file() for p in result)
    assert files() <= set(result)
    return sorted(result)


def load(create=False):
    if create:
        assert not SEAL.exists() and not any(target(v).exists() for v in VERSIONS)
    raw = panel.b.fresh.read(panel.PATH)
    items = raw["entries"]
    assert raw["run"] == 2729 and raw["priorCount"] == 405760
    assert tuple(item["version"] for item in items) == VERSIONS
    ids = [a for item in items for a in panel.prior.panel.attempts(item)]
    assert (
        len(ids) == len(set(ids)) == 16384 and panel.digest(sorted(ids)) == raw["ids"]
    )
    if create:
        prior = panel.archive()
        assert prior.isdisjoint(ids) and panel.digest(sorted(prior)) == raw["prior"]
    for e in items:
        assert len(e["checks"]) == 32 and all(len(c) == 8 for c in e["checks"])
        np.testing.assert_array_equal(
            np.array(e["matched"]).reshape(2, 16).sum(1), [8, 8]
        )
    doc = frozen.prepare([sha(p) for p in (read.PATH, *frozen.BACKBONES.values())])
    with np.load(frozen.PATH) as f:
        assert set(f.files) == set(doc)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    deps = sorted(files() | loaded()) if create else paths()
    record = {
        "run": 2737,
        "files": {str(p.relative_to(REPO)): sha(p) for p in deps},
        "attempts": raw["ids"],
        "prior": raw["prior"],
        "priorCount": raw["priorCount"],
        "sampling": frozen.data.SEED,
        "seeds": list(SEEDS),
        "draws": DRAWS,
        "names": list(frozen.NAMES),
        "schedules": list(frozen.SCHEDULES),
        "delay": 2,
        "protect": list(PROTECT),
        "registration": "bc5585829afb716f2a1751d07272afb6f97c0e35",
        "candidates": list(frozen.CANDIDATES),
        "primary": "136 simultaneous one-sided 95% lower bounds. S vs f and each internal vs S, f, direct and relationOff. Four matched-return gains for replication. For internal advantage all comparisons and five safeguards.",
        "controls": list(frozen.CONTROLS),
        "secondary": "32 separate simultaneous bounds for neutral 0.8B vs neutralOff, neutralDirect, original internal, full. Both alarm vs neutralOff overall for replication. No promotion.",
    }
    if create:
        with SEAL.open("x") as f:
            print(json.dumps(record, sort_keys=True, indent=2, allow_nan=False), file=f)
    assert json.loads(SEAL.read_text()) == record
    return items, panel.digest(record), doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
