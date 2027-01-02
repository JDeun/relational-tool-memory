"""R4912. Bind the reply-odds forecasts and scoring code before label access."""

import json
from pathlib import Path

import rtm_carry_online_budget_odds_forecasts as forecast
import rtm_carry_online_budget_short_seal as earlier
import torch

predict, export = forecast.pred, forecast.export
data = predict.inputs
panels = data.panels
domains = panels.domains
REPO = earlier.REPO
SEAL = panels.ROOT / "rtm-autoresearch-4912-odds-commitment.json"
REGISTER = forecast.value.REG
sha = predict.sha
SEEDS = forecast.SEEDS


def target(v):
    assert v in domains.VERSIONS
    return panels.ROOT / f"rtm-autoresearch-{v}-odds-outcomes.json.gz"


def required():
    root = Path(__file__).resolve().parent
    deps = {
        root / f"rtm_carry_online_budget_odds_{stem}.py"
        for stem in (
            "domains",
            "panel",
            "inputs",
            "predict",
            "export",
            "value",
            "forecasts",
            "seal",
            "trial",
        )
    }
    deps.update(earlier.required())
    deps.update([export.INPUT, export.RESULT, earlier.SEAL])
    for i in range(4):
        deps.update(
            [
                panels.panel(i).PATH,
                data.path(i),
                predict.output(i),
                predict.output(i).with_suffix(".json"),
                predict.crossed(i),
                forecast.value.path(i),
                forecast.path(i),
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
    gemma, meta = export.verify()
    assert meta["sha256"] == sha(export.RESULT)
    for i in range(4):
        item = panels.b.fresh.read(panels.panel(i).PATH)
        assert item["run"] == 4886 + i
        assert tuple(x["version"] for x in item["entries"]) == domains.versions(i)
        history = panels.include(history, item)
        doc, record = forecast.verify(i, gemma[i])
        records.append(
            {
                "ids": item["ids"],
                "prior": item["prior"],
                "file": sha(forecast.path(i)),
                "hashes": record["hashes"],
                "prob": record["prob"],
            }
        )
        entries.extend(item["entries"])
        docs.append(doc)
    assert len(history) == 749824 and len(entries) == 32
    deps = (
        sorted(required() | earlier.old.previous.previous.previous.loaded())
        if create
        else paths()
    )
    assert all(p.is_relative_to(REPO) and p.is_file() for p in deps)
    record = {
        "run": 4912,
        "registration": REGISTER,
        "scaling": "Multiply departures from first by min(1, (1-s)/s) at arrival and refresh",
        "predictions": records,
        "prior": initial,
        "files": {str(p.relative_to(REPO)): sha(p) for p in deps},
        "priorCount": 684288,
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
        "primary": "Per candidate require 56 positive lower bounds from the joint family of 168 and 20 nonnegative protected gains vs first. Transfer requires both R4388 candidates.",
    }
    if create:
        with SEAL.open("x") as f:
            print(json.dumps(record, indent=2, sort_keys=True, allow_nan=False), file=f)
    assert record == json.loads(SEAL.read_text())
    return entries, panels.digest(record), docs


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
