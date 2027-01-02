"""R923–926. Publish full path tables and chosen pairs before acquiring any new targets."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_recheck_fresh_inputs as inputs
import torch

b, trial, ROOT = inputs.b, inputs.trial, inputs.ROOT
fresh, audit = inputs.fresh, inputs.audit
MANIFEST = ROOT / "rtm-autoresearch-923-commitment.json"
ARCHIVE = ROOT / "rtm-autoresearch-923-forecasts.json.gz"


def sources():
    modules = (
        inputs,
        fresh,
        inputs.budget,
        inputs.policy,
        inputs.learn,
        inputs.learn.fit,
        inputs.learn.score,
        inputs.budget.history,
        inputs.budget.training,
        inputs.budget.training.replay,
        inputs.budget.training.replay.causes,
        audit,
        inputs.learn.score.check,
    )
    paths = [Path(__file__), *[Path(m.__file__) for m in modules]]
    return audit.trial.sources() | {p.name: b.decoder.sha256_file(p) for p in paths}


def target(v):
    return ROOT / f"rtm-autoresearch-{v}-recheck-outcomes.json.gz"


def rows(data):
    return [s for v in inputs.VERSIONS for s in data["entries"][str(v)]["cells"]]


def verify(data):
    assert data["sources"] == sources() and data["runs"] == list(inputs.VERSIONS)
    assert data["choices"] == inputs.choices(rows(data))
    ids = []
    for v in inputs.VERSIONS:
        item = data["entries"][str(v)]
        assert item["version"] == v and len(item["cells"]) == 32
        with fresh.active(v):
            _, _, flags = audit.assignment(inputs.VERSIONS.index(v), item)
            np.testing.assert_array_equal(flags, item["matched"])
            _, attempts = audit.phases(item["data"])
            assert trial.digest(attempts) == item["data"]["attempts"]
            ids.extend(attempts)
    assert len(ids) == len(set(ids)) == 8192 and inputs.historical().isdisjoint(ids)
    return trial.digest(sorted(ids))


def seal(folder):
    assert (
        not ARCHIVE.exists()
        and not MANIFEST.exists()
        and not any(target(v).exists() for v in inputs.VERSIONS)
    )
    entries = {
        str(v): b.fresh.read(folder / f"r{v}-tree.json.gz") for v in inputs.VERSIONS
    }
    data = {"runs": list(inputs.VERSIONS), "sources": sources(), "entries": entries}
    for v in inputs.VERSIONS:
        assert entries[str(v)]["data"] == b.fresh.read(
            folder / f"r{v}-unlabelled.json.gz"
        )
    data["choices"] = inputs.choices(rows(data))
    ids = verify(data)
    b.fresh.write(ARCHIVE, data)
    item = {
        "commitment": trial.digest(data),
        "archive": b.decoder.sha256_file(ARCHIVE),
        "runs": data["runs"],
        "sources": data["sources"],
        "priorUnique": 45312,
        "freshUnique": 8192,
        "attemptDigest": ids,
        "choices": trial.digest(data["choices"]),
    }
    with MANIFEST.open("x") as stream:
        stream.write(json.dumps(item, sort_keys=True, indent=2) + "\n")
    print(item["commitment"], ids, flush=True)


def published():
    doc = json.loads(MANIFEST.read_bytes())
    assert doc["archive"] == b.decoder.sha256_file(ARCHIVE)
    data = b.fresh.read(ARCHIVE)
    assert doc["sources"] == data["sources"] == sources()
    assert doc["commitment"] == trial.digest(data)
    assert doc["choices"] == trial.digest(data["choices"])
    return data, doc


def execute(v, key):
    data, doc = published()
    assert key == doc["commitment"] and not target(v).exists()
    entry = data["entries"][str(v)]
    with fresh.active(v):
        observed = b.decoder.excursion.outcomes(
            entry, key, audit.signed.study.study.RUNS
        )
        arc = {"run": v, "seal": key, "outcomes": observed}
        b.fresh.write(target(v), arc)
        assert audit.signed.study.run.outcomes(arc | {"sealed": entry}).shape == (
            32,
            64,
        )
    print(v, b.decoder.sha256_file(target(v)), flush=True)


def compare(errors, a, ref, novel, matched, phase):
    d = errors[ref] - errors[a]
    row = inputs.learn.score.check.compare(d)
    row.update(
        novel=float(d[novel].mean()),
        matched=float(d[matched].mean()),
        unmatched=float(d[~matched].mean()),
        byPhase={
            name: float(d[phase == j].mean())
            for j, name in enumerate(inputs.learn.score.phases.NAMES)
        },
    )
    row["pass"] = row["pass"] and row["gain"] >= 0.0005 and row["novel"] >= 0
    return row


def evaluate(predictions, choices, y, novel, matched, phase):
    p = np.array([r["p"] for r in predictions])
    assert (
        p.shape == (128, 28, 64)
        and np.isfinite(p).all()
        and 0 <= p.min()
        and p.max() <= 1
    )
    loss = (p - y[:, None, :]) ** 2
    errors = {
        k: (np.array([r[k] for r in predictions]) - y) ** 2 for k in ("none", "all")
    }
    errors["random"] = loss.mean(1)
    for k, v in choices.items():
        assert len(v) == 128 and np.isin(v, range(28)).all()
        errors[k] = loss[np.arange(128), v]
    scores = {k: float(l.mean()) for k, l in errors.items()}
    direct = [k for k in choices if k not in ("linear", "bilinear")]
    best = min(scores[k] for k in [*direct, "random"])
    value = {
        k: compare(errors, "value", k, novel, matched, phase)
        for k in errors
        if k != "value"
    }
    learned = {}
    for k in ("linear", "bilinear"):
        r = compare(errors, k, "value", novel, matched, phase)
        r["vsBest"] = best - scores[k]
        r["pass"] = r["pass"] and r["vsBest"] >= 0.0005
        learned[k] = r
    return {
        "brier": scores,
        "valueGains": value,
        "learned": learned,
        "vsNoCheckPass": value["none"]["pass"],
        "equalBudgetPass": value["random"]["pass"]
        and all(scores["value"] < scores[k] for k in direct if k != "value"),
        "withinEight": value["all"]["gain"] >= -0.0005,
    }


def report():
    data, doc = published()
    assert verify(data) == doc["attemptDigest"]
    y, novel, matched, phases, hashes = [], [], [], [], {}
    for v in inputs.VERSIONS:
        item = data["entries"][str(v)]
        arc = b.fresh.read(target(v))
        assert arc["run"] == v and arc["seal"] == doc["commitment"]
        with fresh.active(v):
            y.extend(audit.signed.study.run.outcomes(arc | {"sealed": item}))
            phases.extend(audit.phases(item["data"])[0])
        novel.extend(item["data"]["novel"])
        matched.extend(item["matched"])
        hashes[str(v)] = b.decoder.sha256_file(target(v))
    result = evaluate(
        rows(data),
        data["choices"],
        np.asarray(y),
        np.asarray(novel, bool),
        np.asarray(matched, bool),
        np.asarray(phases),
    )
    return {
        "runs": data["runs"],
        "commitment": doc["commitment"],
        "outcomes": hashes,
        "priorUnique": 45312,
        "newTargets": 8192,
        "totalUnique": 53504,
        **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seal", type=Path)
    group.add_argument("--cohort", type=int, choices=inputs.VERSIONS)
    group.add_argument("--score", action="store_true")
    parser.add_argument("--published")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.seal:
        seal(args.seal)
    elif args.cohort:
        execute(args.cohort, args.published)
    else:
        b.decoder.print_report(report())
