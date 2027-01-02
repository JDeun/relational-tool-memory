"""R2463. Precommit observations, frozen forecasts and scoring before asking for outcomes."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_recall_seal as previous
import rtm_carry_online_current_trust_frozen as frozen
import torch

read = frozen.read
panel = read.data.panel
sha = read.model.sha
REPO = previous.REPO
SEAL = panel.PATH.with_name("rtm-autoresearch-2463-trust-commitment.json")
VERSIONS = panel.fresh.VERSIONS
SEEDS = (246501, 246502)
DRAWS = 20000
PROTECT = previous.PROTECT


def target(v):
    assert v in VERSIONS
    return SEAL.with_name(f"rtm-autoresearch-{v}-trust-outcomes.json.gz")


def files():
    deps = {p.resolve() for p in previous.paths() if p.suffix == ".py"}
    here = Path(__file__).resolve().parent
    for k in (
        "domains",
        "panel",
        "inputs",
        "responses",
        "read",
        "transferred",
        "frozen",
        "seal",
        "trial",
        "trial_checks",
        "allocation",
        "centered",
        "port",
        "isotonic",
        "fit",
        "data",
        "train",
        "score",
    ):
        deps.add(here / f"rtm_carry_online_current_trust_{k}.py")
    deps.update(
        [
            panel.PATH,
            panel.earlier.PATH,
            read.data.PATH,
            read.PATH,
            read.TIME,
            frozen.SOURCE,
            frozen.PATH,
            *frozen.BACKBONES.values(),
            *frozen.REFERENCES.values(),
            *read.APPROACHES.values(),
            read.cal.PATH,
            read.REFERENCE.PATHS["0.8B"],
            read.alarm.anchor.WEIGHTS,
            panel.b.decoder.plan.WEIGHTS,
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
    assert raw["run"] == 2453 and raw["priorCount"] == 356608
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
        "run": 2463,
        "files": {str(p.relative_to(REPO)): sha(p) for p in deps},
        "attempts": raw["ids"],
        "prior": raw["prior"],
        "priorCount": raw["priorCount"],
        "sampling": read.data.SEED,
        "seeds": list(SEEDS),
        "draws": DRAWS,
        "names": list(frozen.NAMES),
        "schedules": list(frozen.SCHEDULES),
        "delay": 2,
        "protect": list(PROTECT),
        "registration": "9baf3cb3fd436eb1f8fe55fdfc30f981fe9acf3d",
        "tests": [
            "alarm Gemma over its linearization on all in both environments",
            "calibrated 0.8B over original on all under both schedules in both environments",
        ],
        "candidates": list(frozen.CANDIDATES),
        "assignment": "Group by review slot and mismatch within each environment and schedule. Hold group means fixed in resampling.",
        "specific": "Within a schedule, require both environments to beat every peer on all and matchedReturn with positive lower bounds, no mean harm on protected masks vs none, positive lower bound for allocation on all and >=1% changes vs the corresponding ablation",
    }
    if create:
        with SEAL.open("x") as f:
            print(json.dumps(record, sort_keys=True, indent=2, allow_nan=False), file=f)
    assert json.loads(SEAL.read_text()) == record
    return items, panel.digest(record), doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
