"""R2076. Commit paired inputs, frozen forecasts, signed trial code and seeds."""

import json
from pathlib import Path

import numpy as np
import rtm_carry_delivery_surrogate_commitment as old
import rtm_carry_transfer_prospective_frozen as frozen
import torch

study = frozen.study
panel = study.panel
model = frozen.model
sha = frozen.sha
SEAL = panel.PATH.with_name("rtm-autoresearch-2076-commitment.json")
SEEDS = (207701, 207702)
VERSIONS = panel.fresh.VERSIONS


def target(v):
    assert v in VERSIONS
    return SEAL.with_name(f"rtm-autoresearch-{v}-transfer-outcomes.json.gz")


def paths():
    files = {p for p in old.paths() if p.suffix == ".py"}
    here = Path(__file__).resolve().parent
    for name in (
        "basis",
        "calibration",
        "calibration_trial",
        "clock",
        "decompose",
        "domains",
        "expire",
        "expire_trial",
        "panel",
        "prospective",
        "prospective_checks",
        "prospective_frozen",
        "prospective_large",
        "prospective_seal",
        "prospective_trial",
        "prospective_trial_checks",
        "read",
        "size",
        "size_frozen",
        "size_trial",
        "twins",
        "twins_trial",
    ):
        files.add(here / f"rtm_carry_transfer_{name}.py")
    files.update(
        [
            panel.PATH,
            study.PATH,
            study.FROZEN,
            study.TIMES,
            frozen.large.PATH,
            frozen.PATH,
            model.PATH,
            model.basis.PATH,
            model.size.frozen.PATH,
            model.size.model.source.PATH,
            *study.small.WEIGHTS,
        ]
    )
    assert len({p.name for p in files}) == len(files)
    return sorted(files)


def load(create=False):
    raw = panel.b.fresh.read(panel.PATH)
    items = raw["entries"]
    assert raw["run"] == 2071 and raw["priorCount"] == 258304
    assert tuple(e["version"] for e in items) == VERSIONS
    ids = [a for e in items for a in panel.prior.panel.attempts(e)]
    assert len(ids) == len(set(ids)) == 16384 and raw["ids"] == panel.digest(
        sorted(ids)
    )
    if create:
        prior = panel.archive()
        assert (
            len(prior) == 258304
            and prior.isdisjoint(ids)
            and panel.digest(sorted(prior)) == raw["prior"]
        )
    for e in items:
        assert len(e["checks"]) == 32 and all(len(c) == 8 for c in e["checks"])
        np.testing.assert_array_equal(
            np.array(e["matched"]).reshape(2, 16).sum(1), [8, 8]
        )
    study.small.verify_weights()
    p = frozen.prepare(sha(frozen.large.PATH), sha(study.FROZEN))
    with np.load(frozen.PATH, allow_pickle=False) as saved:
        assert set(saved.files) == set(p)
        for k, v in p.items():
            np.testing.assert_array_equal(saved[k], v)
    assert p["forecast"].shape == (2, 16, 256, 17, 64)
    with study.active():
        groups, _, _ = model.groups(study.small.read(study.PATH))
    h = p["pairs"][:, 0]
    record = {
        "run": 2076,
        "files": {path.name: sha(path) for path in paths()},
        "attempts": raw["ids"],
        "prior": raw["prior"],
        "priorCount": 258304,
        "seeds": list(SEEDS),
        "draws": 50000,
        "sampling": study.SEED,
        "histories": [len(np.unique(h[h // 128 == j])) for j in range(2)],
        "pairs": [int((h // 128 == j).sum()) for j in range(2)],
        "minHistoriesPerPanel": 64,
        "names": list(model.NAMES),
        "primary": "2B delivered minus flipped retention benefit, usual and usual minus shifted",
        "requiredUpperBound": 0,
        "secondary": "large expire",
        "minimumGain": 0.0005,
    }
    if create:
        assert not any(target(v).exists() for v in VERSIONS)
        with SEAL.open("x") as handle:
            json.dump(record, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
    assert json.loads(SEAL.read_text()) == record
    return items, panel.digest(record), p, groups


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
