"""R1928. Bind fresh observations, every possible lookup, policies and the trial before outcomes."""

import json
from pathlib import Path

import numpy as np
import rtm_carry_delivery_frozen as model
import rtm_trust_receipt_commitment as prior
import torch

fresh = model.fresh
panel = fresh.panel
sha = fresh.sha
review = fresh.data.review
trial = review.trial
RULES = fresh.study.RULES + model.old.EXTRA
NAMES = RULES + review.NAMES[-3:]
PRIMARY = NAMES.index("expected_internal")
SEAL = model.PATH.with_name("rtm-autoresearch-1928-commitment.json")
VERSIONS = panel.fresh.VERSIONS


def target(v):
    assert v in VERSIONS
    return SEAL.with_name(f"rtm-autoresearch-{v}-delivery-outcomes.json.gz")


def paths():
    here = Path(__file__).resolve().parent
    files = {p for p in prior.paths() if p.suffix == ".py"}
    files.update(
        here / ("rtm_carry_delivery_" + name + ".py")
        for name in (
            "tree",
            "mixture",
            "mixture_score",
            "review",
            "review_data",
            "review_score",
            "training_receipts",
            "policy",
            "policy_score",
            "expected",
            "expected_score",
            "domains",
            "panel",
            "fresh",
            "frozen",
            "commitment",
            "transfer",
            "transfer_checks",
        )
    )
    files.update(
        [
            Path(module.__file__).resolve()
            for module in (
                model.study,
                model.study.net,
                model.base,
                panel.history,
                panel.train.prior,
                panel.train.prior.receipts,
                panel.previous.prev.timing.panel.signed,
                panel.provider,
                panel.fresh.old,
            )
        ]
    )
    files.update(
        [
            panel.PATH,
            fresh.BASE,
            fresh.REVIEW,
            model.expected.PATH,
            model.policy.PATH,
            model.PATH,
            model.TIMES,
        ]
    )
    assert len({p.name for p in files}) == len(files)
    return sorted(files)


def archive(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def load(create=False):
    raw = panel.b.fresh.read(panel.PATH)
    entries = raw["entries"]
    assert tuple(t["version"] for t in entries) == VERSIONS
    ids = [a for item in entries for a in panel.panel.attempts(item)]
    assert (
        len(set(ids)) == len(ids) == 16384 and panel.digest(sorted(ids)) == raw["ids"]
    )
    if create:
        earlier = panel.archive()
        assert (
            len(earlier) == raw["priorCount"]
            and panel.digest(sorted(earlier)) == raw["prior"]
            and earlier.isdisjoint(ids)
        )
    base, doc, frozen = map(archive, (fresh.BASE, fresh.REVIEW, model.PATH))
    for d, p in zip(
        (base, doc, frozen), (panel.PATH, fresh.BASE, fresh.REVIEW), strict=True
    ):
        assert str(d["source"]) == sha(p)
    assert (
        (sha(model.expected.PATH), sha(model.policy.PATH))
        == tuple(frozen["weights"])
        == (model.LOCK, model.expected.LOCK)
    )
    assert (
        tuple(frozen["names"]) == model.old.EXTRA
        and tuple(doc["rules"]) == fresh.study.RULES
    )
    assert (
        len(set(NAMES)) == 20
        and frozen["checks"].shape == (2, 6)
        and np.max(abs(frozen["checks"])) < 1e-8
    )
    np.testing.assert_array_equal(frozen["ordinary"], [6, 0])
    np.testing.assert_array_equal(base["priors"], fresh.run.priors())
    assert tuple(base["names"]) == fresh.run.NAMES
    decision, impact = fresh.study.decide(
        doc["posterior"], doc["predictions"][:, :, doc["location"]]
    )
    np.testing.assert_array_equal(decision, doc["choice"])
    np.testing.assert_array_equal(impact, doc["impact"])
    np.testing.assert_array_equal(decision[0], frozen["off"])
    x = torch.from_numpy(doc["x"])
    assert x.shape == (256, 16, 4, 2, 8) and np.isfinite(frozen["scores"]).all()
    chosen = model.policy.choose(x[None], torch.from_numpy(frozen["scores"])).numpy()
    np.testing.assert_array_equal(chosen, frozen["choice"])
    doc["choice"] = np.concatenate([decision, chosen])
    assert doc["choice"].shape == (17, 256, 16)
    record = {
        "run": 1928,
        "files": {p.name: sha(p) for p in paths()},
        "attempts": raw["ids"],
        "prior": raw["prior"],
        "priorCount": raw["priorCount"],
        "primary": NAMES[PRIMARY],
        "names": list(NAMES),
        "cases": list(trial.CASES),
        "minimumGain": 0.0005,
        "draws": 50000,
        "seeds": [192901, 192902],
        "secondary": ["impact", "likely"],
    }
    if create:
        assert not any(target(v).exists() for v in VERSIONS)
        with SEAL.open("x") as f:
            json.dump(record, f, sort_keys=True, indent=2)
            f.write("\n")
    assert json.loads(SEAL.read_text()) == record
    return entries, panel.digest(record), doc, base


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
