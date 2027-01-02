"""R2177. Bind observations, decisions, paired ablations and analysis before labels."""

import json
from pathlib import Path

import numpy as np
import rtm_carry_online_current_prospective_frozen as frozen
import rtm_carry_online_seal as previous
import torch

read = frozen.read
panel = read.data.panel
sha = read.model.sha
SEAL = panel.PATH.with_name("rtm-autoresearch-2177-commitment.json")
VERSIONS = panel.fresh.VERSIONS
SEEDS = (217801, 217802)
DRAWS = 20000


def paths():
    files = {p for p in previous.paths() if p.suffix == ".py"}
    here = Path(__file__).resolve().parent
    for name in (
        "review_selection",
        "review_inputs",
        "review_read",
        "review_delayed",
        "review_score",
        "review_verify",
        "utility",
        "utility_fit",
        "utility_delayed",
        "utility_score",
        "utility_audit",
        "verified",
        "verified_score",
        "conditional",
        "conditional_fit",
        "conditional_delayed",
        "conditional_score",
        "anchor_gap",
        "anchor_fit",
        "domains",
        "panel",
        "prefixes",
        "prospective_read",
        "prospective_frozen",
        "prospective_seal",
        "prospective_trial",
        "prospective_checks",
        "pair",
        "repair",
        "repair_inputs",
        "preserved",
        "twins",
        "states",
        "prefix",
        "score",
    ):
        files.add(here / f"rtm_carry_online_current_{name}.py")
    files.update(
        [
            here / "rtm_carry_online_current.py",
            read.anchor.WEIGHTS,
            read.prior.WEIGHTS,
            panel.PATH,
            read.data.PATH,
            read.PATH,
            read.TIME,
            frozen.PATH,
            panel.b.decoder.plan.WEIGHTS,
        ]
    )
    assert len(files) == len({p.name for p in files})
    return sorted(files)


def target(v):
    assert v in VERSIONS
    return SEAL.with_name(f"rtm-autoresearch-{v}-trust-outcomes.json.gz")


def load(create=False):
    if create:
        assert not any(target(v).exists() for v in VERSIONS)
    raw = panel.b.fresh.read(panel.PATH)
    items = raw["entries"]
    assert raw["run"] == 2172 and raw["priorCount"] == 291072
    assert tuple(e["version"] for e in items) == VERSIONS
    ids = [a for item in items for a in panel.prior.panel.attempts(item)]
    assert (
        len(ids) == len(set(ids)) == 16384 and panel.digest(sorted(ids)) == raw["ids"]
    )
    if create:
        prior = panel.archive()
        assert len(prior) == 291072 and prior.isdisjoint(ids)
        assert panel.digest(sorted(prior)) == raw["prior"]
    for e in items:
        assert len(e["checks"]) == 32 and all(len(c) == 8 for c in e["checks"])
        np.testing.assert_array_equal(
            np.array(e["matched"]).reshape(2, 16).sum(1), [8, 8]
        )
    doc = frozen.prepare(sha(read.PATH))
    with np.load(frozen.PATH) as f:
        assert set(f.files) == set(doc)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    record = {
        "run": 2177,
        "files": {p.name: sha(p) for p in paths()},
        "attempts": raw["ids"],
        "prior": raw["prior"],
        "priorCount": raw["priorCount"],
        "sampling": read.data.SEED,
        "seeds": list(SEEDS),
        "draws": DRAWS,
        "names": list(frozen.NAMES),
        "primary": "relationOff_wrongOnly minus relationOff Brier, lower bound positive in both panels",
        "cost": read.data.trial.score.review.PRICE,
        "delay": 2,
        "secondary": "internal beats all 7 on net loss, decision change >= 1%, no phase or novel harm",
    }
    if create:
        with SEAL.open("x") as f:
            print(json.dumps(record, sort_keys=True, indent=2, allow_nan=False), file=f)
    assert json.loads(SEAL.read_text()) == record
    return items, panel.digest(record), doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
