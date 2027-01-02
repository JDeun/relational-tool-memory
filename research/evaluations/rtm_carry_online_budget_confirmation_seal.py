"""R5472. Verify non-target inputs, fixed forecasts, code and source hashes."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_score as score
import rtm_carry_online_budget_variance_seal as past
import rtm_carry_online_current_spread_seal as spread
import torch

m = score.choices
pred = m.binding.pred
panels = pred.inputs.panels
domains = panels.domains
REPO = spread.REPO
SEAL = m.ROOT / "rtm-autoresearch-5472-confirmation-commitment.json"
REGISTER = domains.REG
sha = pred.sha


def target(v):
    if v not in domains.VERSIONS:
        raise ValueError("Unknown cohort")
    return m.ROOT / f"rtm-autoresearch-{v}-confirmation-outcomes.json.gz"


def required():
    source = Path(__file__).resolve().parent
    deps = {
        source / f"rtm_carry_online_budget_confirmation_{k}.py"
        for k in (
            "domains",
            "panel",
            "inputs",
            "predict",
            "export",
            "value",
            "duration",
            "binding",
            "evidence",
            "choices",
            "replay",
            "score",
            "seal",
            "trial",
        )
    }
    deps.update(
        [
            past.SEAL,
            m.ROOT / "rtm-autoresearch-5471-confirmation-replay.json",
            pred.NORMAL,
            pred.dual.fit.base.rank.PATH,
            pred.routed.CONTROL,
            m.f.raw.port.base.TABLE,
        ]
    )
    for name, _ in pred.SOURCES:
        deps.add(m.ROOT / f"rtm-autoresearch-{name}.json")
    for training in pred.MODELS:
        deps.update(training.output(seed) for seed in pred.dual.train.SEEDS)
    for tag, _, first in m.base.old.ctx.TRAIN:
        deps.add(m.ROOT / f"rtm-autoresearch-{tag}-commitment.json")
        deps.update(
            m.ROOT / f"rtm-autoresearch-{first + i}-{tag.split('-')[1]}-scores.npz"
            for i in range(4)
        )
    for i in range(4):
        deps.update(m.sources(i))
        deps.update(
            [
                panels.earlier.panel(i).PATH,
                panels.panel(i).PATH,
                pred.output(i).with_suffix(".json"),
                m.path(i),
            ]
        )
    return {p.resolve() for p in deps}


def paths():
    files = json.loads(SEAL.read_text())["files"]
    deps = {(REPO / k).resolve() for k in files}
    assert required() <= deps and len(deps) == len(files)
    assert all(x.is_relative_to(REPO) and x.is_file() for x in deps)
    return sorted(deps)


def verify(i):
    with np.load(m.path(i)) as z, np.load(pred.inputs.path(i)) as d:
        assert int(z["run"]) == 5467 + i and str(z["registration"]) == REGISTER
        assert tuple(z["files"]) == tuple(x.name for x in m.sources(i))
        assert tuple(z["sources"]) == tuple(sha(x) for x in m.sources(i))
        assert tuple(z["methods"]) == m.NAMES and tuple(z["arms"]) == m.ARMS
        assert (
            tuple(z["rates"]) == score.RATES
            and tuple(z["schedules"]) == score.SCHEDULES
        )
        hashes = z["forecasts"].tolist()
        assert len(hashes) == 20 and all(len(bytes.fromhex(h)) == 32 for h in hashes)
        mass = z["mass"]
        assert mass.shape == (5, 2, 2, 256, 9, 3) and (mass >= 0).all()
        np.testing.assert_allclose(mass.sum(-1), 1, atol=1e-14, rtol=0)
        data = z["conditional"]
        assert data.shape == (2, 2, 2, 256, 64, 26, 2)
        assert np.isfinite(data).all() and not data[..., 20, :].any()
        due = d["steps"][:, 5] + 2
        assert not data[:, :, :, np.arange(64) < due[:, None]].any()
    with patch.object(m.f.budget, "pred", pred):
        budget = m.f.budget.audit(i)
    budget["trial"] = 5444 + i
    return {"forecastHashes": hashes, "choices": sha(m.path(i)), "prefix": budget}


def load(create=False):
    if create:
        assert not SEAL.exists() and not any(
            target(v).exists() for v in domains.VERSIONS
        )
    history = panels.archive()
    initial = panels.digest(sorted(history))
    items = []
    panels_info = []
    for i in range(4):
        doc = panels.b.fresh.read(panels.panel(i).PATH)
        assert doc["run"] == 5432 + i and tuple(
            v["version"] for v in doc["entries"]
        ) == domains.versions(i)
        history = panels.include(history, doc)
        items.extend(doc["entries"])
        panels_info.append({"ids": doc["ids"], "prior": doc["prior"], **verify(i)})
    assert len(history) == 946432 and len(items) == 32
    files = sorted(required() | spread.loaded()) if create else paths()
    assert all(x.is_relative_to(REPO) and x.is_file() for x in files)
    record = {
        "run": 5472,
        "registration": REGISTER,
        "priorCount": 880896,
        "requests": 65536,
        "prior": initial,
        "predictions": panels_info,
        "files": {str(x.relative_to(REPO)): sha(x) for x in files},
        "methods": list(m.NAMES),
        "arms": list(m.ARMS),
        "comparisons": [list(row) for row in score.CONTRASTS],
        "seeds": list(score.SEEDS),
        "draws": score.DRAWS,
        "delay": 2,
        "rates": list(score.RATES),
        "sampling": list(pred.inputs.SEEDS),
        "allocation": list(m.evidence.SEEDS),
        "target": score.TARGET,
        "schedules": list(score.SCHEDULES),
        "trainingOrders": list(pred.dual.train.SEEDS),
        "axes": "schedule error backbone history request method possible binary outcome",
        "primary": "400 strictly positive simultaneous lower bounds, zero losses below -1e-12 on both sets of 40 windows, and both means strictly above target",
    }
    if create:
        with SEAL.open("x") as fp:
            print(
                json.dumps(record, sort_keys=True, indent=2, allow_nan=False), file=fp
            )
    assert json.loads(SEAL.read_text()) == record
    return items, panels.digest(record)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
