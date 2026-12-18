"""R2249. Commit the new observations, 13 forecasts and evaluation before targets."""

import json
from pathlib import Path

import numpy as np
import rtm_carry_online_current_explore_frozen as frozen
import rtm_carry_online_current_prospective_seal as previous
import torch

read = frozen.read
panel = read.data.panel
sha = read.model.sha
SEAL = panel.PATH.with_name("rtm-autoresearch-2249-commitment.json")
VERSIONS = panel.fresh.VERSIONS
SEEDS = (225001, 225002)
DRAWS = 20000


MAIN = ("relationOff", "direct", "mlp", "originalInternal")
PROTECT = ("change", "fault", "returnedFault", "novel")
PRICE = 0.0001


def paths():
    files = {p for p in previous.paths() if p.suffix == ".py"}
    here = Path(__file__).resolve().parent
    names = (
        "evidence",
        "decay",
        "decay_score",
        "postcheck",
        "postcheck_fit",
        "postcheck_score",
        "scalar",
        "arrival",
        "arrival_score",
        "elapsed",
        "matched_age",
        "matched_age_score",
        "direction",
        "asymmetric",
        "explore",
        "explore_fit",
        "explore_domains",
        "explore_panel",
        "explore_inputs",
        "explore_read",
        "explore_frozen",
        "explore_seal",
        "explore_trial",
        "explore_parts",
        "explore_trial_checks",
        "explore_checks",
        "elapsed_score",
        "recovery_gate",
        "recovery_gate_score",
        "scalar_score",
    )
    files.update(here / f"rtm_carry_online_current_{k}.py" for k in names)
    files.update(
        (
            panel.PATH,
            read.data.PATH,
            read.PATH,
            read.TIME,
            frozen.PATH,
            *read.FILES,
            frozen.asym.PATH,
            frozen.scalar.PATH,
            read.data.post.PATH,
            read.data.post.evidence.PATH,
            panel.b.decoder.plan.WEIGHTS,
        )
    )
    assert len(files) == len({p.name for p in files})
    return sorted(files)


def target(v):
    assert v in VERSIONS
    return SEAL.with_name(f"rtm-autoresearch-{v}-exposure-outcomes.json.gz")


def load(create=False):
    if create:
        assert not any(target(v).exists() for v in VERSIONS)
    raw = panel.b.fresh.read(panel.PATH)
    items = raw["entries"]
    assert raw["run"] == 2244 and raw["priorCount"] == 307456
    assert tuple(e["version"] for e in items) == VERSIONS
    ids = [a for item in items for a in panel.prior.panel.attempts(item)]
    assert (
        len(ids) == len(set(ids)) == 16384 and panel.digest(sorted(ids)) == raw["ids"]
    )
    if create:
        prior = panel.archive()
        assert len(prior) == 307456 and prior.isdisjoint(ids)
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
        "run": 2249,
        "files": {p.name: sha(p) for p in paths()},
        "attempts": raw["ids"],
        "prior": raw["prior"],
        "priorCount": raw["priorCount"],
        "sampling": read.data.SEED,
        "seeds": list(SEEDS),
        "draws": DRAWS,
        "names": list(frozen.NAMES),
        "main": list(MAIN),
        "cost": PRICE,
        "delay": 2,
        "protect": list(PROTECT),
        "primary": "Both schedules, all and matched returned rule, all main lower bounds positive",
        "additional": "All reviewed comparators positive overall lower bounds and no protected mean loss against no review",
        "registration": "272cf95d",
    }
    if create:
        with SEAL.open("x") as f:
            print(json.dumps(record, sort_keys=True, indent=2, allow_nan=False), file=f)
    assert json.loads(SEAL.read_text()) == record
    return items, panel.digest(record), doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
