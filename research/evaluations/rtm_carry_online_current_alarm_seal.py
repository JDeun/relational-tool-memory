"""R2279. Commit the new observations, 18 forecasts and evaluation before targets."""

import json
from pathlib import Path

import numpy as np
import rtm_carry_online_current_alarm_frozen as frozen
import rtm_carry_online_current_explore_seal as previous
import torch

read = frozen.read
panel = read.data.panel
sha = read.model.sha
SEAL = panel.PATH.with_name("rtm-autoresearch-2279-commitment.json")
REPO = Path(__file__).resolve().parents[2]
EXTRA = SEAL.with_name("rtm-autoresearch-2279-dependencies.txt")
VERSIONS = panel.fresh.VERSIONS
SEEDS = (228001, 228002)
DRAWS = 20000


PROTECT = ("change", "fault", "matchedReturn", "returnedFault", "novel")
PRICE = 0.0001


def paths():
    files = {p for p in previous.paths() if p.suffix == ".py"}
    here = Path(__file__).resolve().parent
    for name in (
        "opportunity",
        "deadline",
        "alarms",
        "alarm_domains",
        "alarm_panel",
        "alarm_inputs",
        "alarm_read",
        "alarm_frozen",
        "alarm_seal",
        "alarm_trial",
        "alarm_parts",
        "alarm_checks",
        "distill",
        "distill_delayed",
        "threshold",
        "threshold_delayed",
        "anchor_delayed",
    ):
        files.add(here / f"rtm_carry_online_current_{name}.py")
    files.update(
        (
            panel.PATH,
            panel.earlier.PATH,
            panel.earlier.earlier.PATH,
            read.data.PATH,
            read.PATH,
            read.TIME,
            frozen.PATH,
            read.anchor.WEIGHTS,
            *frozen.SOURCES.values(),
            panel.b.decoder.plan.WEIGHTS,
        )
    )
    more = EXTRA.read_text().splitlines()
    assert len(more) == 501 and more == sorted(set(more))
    files.add(EXTRA)
    for name in more:
        module = (REPO / name).resolve()
        assert (
            module.is_relative_to(REPO) and module.suffix == ".py" and module.is_file()
        )
        files.add(module)
    return sorted({p.resolve() for p in files})


def target(v):
    assert v in VERSIONS
    return SEAL.with_name(f"rtm-autoresearch-{v}-alarm-outcomes.json.gz")


def load(create=False):
    if create:
        assert not any(target(v).exists() for v in VERSIONS)
    raw = panel.b.fresh.read(panel.PATH)
    items = raw["entries"]
    assert raw["run"] == 2274 and raw["priorCount"] == 323840
    assert tuple(e["version"] for e in items) == VERSIONS
    ids = [a for item in items for a in panel.prior.panel.attempts(item)]
    assert (
        len(ids) == len(set(ids)) == 16384 and panel.digest(sorted(ids)) == raw["ids"]
    )
    if create:
        prior = panel.archive()
        assert len(prior) == 323840 and prior.isdisjoint(ids)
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
        "run": 2279,
        "files": {str(p.relative_to(REPO)): sha(p) for p in paths()},
        "attempts": raw["ids"],
        "prior": raw["prior"],
        "priorCount": raw["priorCount"],
        "sampling": read.data.SEED,
        "seeds": list(SEEDS),
        "draws": DRAWS,
        "names": list(frozen.NAMES),
        "unmixed": list(frozen.PURE),
        "mixed": list(frozen.BLENDED),
        "cost": PRICE,
        "delay": 2,
        "protect": list(PROTECT),
        "primary": "Both schedules, internal over direct, all and matched return lower bounds positive",
        "additional": "Both schedules, both masks vs every other unmixed policy for internal or every reviewed policy for mix_internal, >=1% changes vs respective ablation and no protected harm",
        "registration": "60ccc122",
    }
    if create:
        with SEAL.open("x") as f:
            print(json.dumps(record, sort_keys=True, indent=2, allow_nan=False), file=f)
    assert json.loads(SEAL.read_text()) == record
    return items, panel.digest(record), doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
