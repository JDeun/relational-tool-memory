"""R4531. Bind all temporal predictions and registered comparisons before scoring."""

import json
from pathlib import Path

import rtm_carry_online_budget_short_budget_audit as budget
import rtm_carry_online_budget_short_score as score
import torch

forecast = score.forecast
predict = forecast.pred
export = forecast.export
old = forecast.old
data = predict.inputs
panels = data.panels
domains = panels.domains
REPO = old.REPO
SEAL = panels.ROOT / "rtm-autoresearch-4531-short-commitment.json"
REGISTER = "fd93cd0aeeb2894befb6fc43b2bfdb1c2247bbbd"
sha = predict.sha
SEEDS = forecast.SEEDS


def target(v):
    assert v in domains.VERSIONS
    return panels.ROOT / f"rtm-autoresearch-{v}-short-outcomes.json.gz"


def required():
    root = Path(__file__).resolve().parent
    deps = {
        root / f"rtm_carry_online_budget_short_{stem}.py"
        for stem in (
            "budget_audit",
            "domains",
            "panel",
            "inputs",
            "predict",
            "export",
            "forecasts",
            "score",
            "seal",
            "trial",
        )
    }
    deps.update(p for p in old.paths() if p.suffix == ".py")
    trigger = predict.common.old.old.old.prior
    deps.update(
        [
            panels.ROOT / "rtm-autoresearch-4531-budget-audit.json",
            predict.routed.CONTROL,
            old.SEAL,
            panels.earlier.earlier.earlier.PATH,
            predict.NORMAL,
            export.INPUT,
            export.RESULT,
            forecast.port.base.TABLE,
            predict.dual.fit.base.rank.PATH,
            panels.b.decoder.plan.WEIGHTS,
            trigger.alarm.anchor.WEIGHTS,
            trigger.REFERENCE.PATHS["0.8B"],
        ]
    )
    for model, (name, _) in zip(predict.MODELS, predict.SOURCES, strict=True):
        deps.add(panels.ROOT / f"rtm-autoresearch-{name}.json")
        deps.update(model.output(seed) for seed in predict.dual.train.SEEDS)
    for j, arm in enumerate(("selective", "routed")):
        deps.update(
            predict.MODELS[j].alt(arm, seed) for seed in predict.dual.train.SEEDS
        )
    for i in range(4):
        deps.update(
            [
                panels.earlier.panel(i).PATH,
                panels.earlier.earlier.panel(i).PATH,
                panels.panel(i).PATH,
                data.path(i),
                predict.output(i),
                predict.output(i).with_suffix(".json"),
                predict.crossed(i),
            ]
        )
    return {p.resolve() for p in deps}


def paths():
    files = json.loads(SEAL.read_text())["files"]
    found = {(REPO / k).resolve() for k in files}
    assert all(p.is_relative_to(REPO) and p.is_file() for p in found)
    assert required() <= found
    return sorted(found)


def load(create=False):
    if create:
        assert not SEAL.exists() and not any(
            target(v).exists() for v in domains.VERSIONS
        )
    history = panels.archive()
    initial = panels.digest(sorted(history))
    records, docs, entries = [], [], []
    saved = json.loads(
        (panels.ROOT / "rtm-autoresearch-4531-budget-audit.json").read_text()
    )
    assert saved == json.loads(json.dumps(budget.report(4)))
    gemma, meta = export.verify()
    assert meta["sha256"] == sha(export.RESULT)
    for i in range(4):
        item = panels.b.fresh.read(panels.panel(i).PATH)
        assert item["run"] == 4509 + i
        assert tuple(x["version"] for x in item["entries"]) == domains.versions(i)
        history = panels.include(history, item)
        d, f, cross, _ = export.load(i)
        doc = forecast.combine(d, f, cross, gemma[i])
        records.append(
            {
                "ids": item["ids"],
                "prior": item["prior"],
                **forecast.commitment(doc),
            }
        )
        entries.extend(item["entries"])
        docs.append(doc)
    assert len(history) == 684288 and len(entries) == 32
    deps = (
        sorted(required() | old.previous.previous.previous.loaded())
        if create
        else paths()
    )
    assert all(p.is_relative_to(REPO) and p.is_file() for p in deps)
    record = {
        "run": 4531,
        "registration": REGISTER,
        "secondary": {
            "methods": list(forecast.EXTRA),
            "measure": "gain vs holding initial read, with current evidence and allocation fixed",
        },
        "predictions": records,
        "prior": initial,
        "files": {str(p.relative_to(REPO)): sha(p) for p in deps},
        "priorCount": 618752,
        "requests": 65536,
        "order": "panel, schedule, training order, candidate, method, history, path, request",
        "candidates": list(forecast.CANDIDATES),
        "methods": list(forecast.METHODS),
        "seeds": list(SEEDS),
        "draws": 20000,
        "schedules": list(forecast.SCHEDULES),
        "delay": 2,
        "assignment": "highest sixth-bit error, split ties",
        "sampling": list(data.SEEDS),
        "trainingOrders": list(predict.dual.train.SEEDS),
        "primary": "Per candidate require 32 positive lower bounds from the joint family of 96 and 20 nonnegative protected gains vs first. Transfer requires both R4388 candidates.",
    }
    if create:
        with SEAL.open("x") as f:
            print(json.dumps(record, indent=2, sort_keys=True, allow_nan=False), file=f)
    assert record == json.loads(SEAL.read_text())
    return entries, panels.digest(record), docs


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
