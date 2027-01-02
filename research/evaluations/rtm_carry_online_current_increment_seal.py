"""R3084. Bind all four readouts, the fitted controls, and scoring before target collection."""

import json
from pathlib import Path

import numpy as np
import rtm_carry_online_current_confirmed_seal as previous
import rtm_carry_online_current_increment_frozen as frozen
import torch

read, panel, sha = frozen.read, frozen.data.panel, frozen.model.sha
REPO = previous.REPO
SEAL = panel.PATH.with_name("rtm-autoresearch-3084-increment-commitment.json")
VERSIONS = panel.fresh.VERSIONS
SEEDS = (308601, 308602)
DRAWS = 20000
PROTECT = previous.PROTECT


def target(v):
    assert v in VERSIONS
    return SEAL.with_name(f"rtm-autoresearch-{v}-increment-outcomes.json.gz")


def files():
    deps = {p for p in previous.paths() if p.suffix == ".py"}
    for name in (
        "domains",
        "panel",
        "inputs",
        "evidence",
        "read",
        "transfer",
        "frozen",
        "seal",
        "trial",
        "trial_checks",
        "replay",
        "audit",
    ):
        deps.add(
            Path(__file__).with_name(f"rtm_carry_online_current_increment_{name}.py")
        )
    deps.update(
        [
            panel.PATH,
            previous.SEAL,
            panel.earlier.PATH,
            frozen.data.PATH,
            frozen.evidence.PATH,
            frozen.evidence.EXPORT,
            read.PATH,
            frozen.PATH,
            *frozen.BACKBONES.values(),
            *frozen.earlier.REFERENCES.values(),
            frozen.fit.PATH,
            frozen.fit.base.PATH,
            panel.b.decoder.plan.WEIGHTS,
            *read.prior.APPROACHES.values(),
            read.prior.cal.PATH,
            read.prior.REFERENCE.PATHS["0.8B"],
            read.prior.alarm.anchor.WEIGHTS,
            *frozen.SOURCES,
        ]
    )
    return {p.resolve() for p in deps}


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
    assert raw["run"] == 3075 and raw["priorCount"] == 438528
    assert tuple(item["version"] for item in items) == VERSIONS
    ids = [a for item in items for a in panel.prior.panel.attempts(item)]
    assert (
        len(ids) == len(set(ids)) == 16384 and panel.digest(sorted(ids)) == raw["ids"]
    )
    if create:
        prior = panel.archive()
        assert prior.isdisjoint(ids) and panel.digest(sorted(prior)) == raw["prior"]
    for item in items:
        assert len(item["checks"]) == 32 and all(len(c) == 8 for c in item["checks"])
        np.testing.assert_array_equal(
            np.array(item["matched"]).reshape(2, 16).sum(1), [8, 8]
        )
    doc = frozen.prepare([sha(p) for p in (read.PATH, *frozen.BACKBONES.values())])
    with np.load(frozen.PATH) as f:
        assert set(f.files) == set(doc)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    deps = sorted(files() | previous.loaded()) if create else paths()
    record = {
        "run": 3084,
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
        "registration": "892f5c1d97a611c3da47586c8a9f9497066a1384",
        "candidates": list(frozen.CANDIDATES),
        "controls": list(frozen.CONTROLS),
        "source": frozen.LOCK,
        "purpose": "Falsification only. Equal average of five probability predictions, no new fitting.",
        "primary": "160 simultaneous one-sided 95% lower bounds. Per backbone require 40 positive bounds and no mean harm on 20 safeguards. Count 32 matched linear comparisons separately.",
    }
    if create:
        with SEAL.open("x") as f:
            print(json.dumps(record, sort_keys=True, indent=2, allow_nan=False), file=f)
    assert json.loads(SEAL.read_text()) == record
    return items, panel.digest(record), doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
