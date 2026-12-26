"""R4940–4955. Publish a secondary correction-only policy before target access."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_odds_trial as primary
import torch

REG = "d84d5d77cf39e091905f231f33d699578a04fc58"
CHECK = "900afc58b87a1e814f37a6540a3651526d9de6ede22aa83b7b23760b5b7c4890"
seal = primary.seal
f = primary.forecast
old = primary.archived
compute = f.changes
joint = old.score.joint.simultaneous
simultaneous = joint.simultaneous
MODES = (
    *f.METHODS[:8],
    "oddsInternal",
    "oddsDirect",
    "oddsOff",
    "oddsF",
    "unscaled",
    "unscaledDirect",
    "unscaledF",
)
PATH = f.ROOT / "rtm-autoresearch-4940-correction-commitment.json"


def changes(doc, t, prob):
    available = np.arange(64) >= (doc["steps"][:, 5] + 2)[:, None, None]
    corrected = available & ((doc["flips"][..., None] & 32) != 0)
    for x in compute(doc, t, prob):
        z = np.concatenate(
            [
                x[:, :8] * corrected,
                x[:, :8][:, [0, 1, 2, 6]],
                x[:, [8, 9, 11]] * corrected,
            ],
            axis=1,
        )
        assert not np.where(available, 0, z).any()
        assert not np.where(corrected, 0, z[:, :8]).any()
        assert not np.where(corrected, 0, z[:, 12:]).any()
        yield z


def plans(docs):
    with patch.object(f, "changes", changes):
        return [f.commitment(i, doc) for i, doc in enumerate(docs)]


def manifest(key, docs, create):
    if create:
        assert not PATH.exists() and not any(
            seal.target(v).exists() for v in seal.domains.VERSIONS
        )
    record = {
        "run": 4940,
        "registration": REG,
        "source": key,
        "code": seal.sha(Path(__file__)),
        "predictions": plans(docs),
        "seeds": seal.SEEDS,
        "methods": MODES,
        "candidates": f.CANDIDATES,
        "joint": 336,
        "draws": 20000,
        "primary": seal.sha(seal.SEAL),
    }
    if create:
        with PATH.open("x") as out:
            print(
                json.dumps(record, sort_keys=True, indent=2, allow_nan=False), file=out
            )
    assert json.loads(PATH.read_text()) == json.loads(json.dumps(record))
    return record["predictions"]


def ref(scores):
    panels = []
    for z in scores["panels"]:
        rows = {}
        for k, row in z["rows"].items():
            rows[k] = {
                "mean": {
                    c: {
                        name: vals[f.METHODS.index(name)]
                        for name in ("internal", "direct", "relationOff", "F")
                    }
                    for c, vals in zip(f.CANDIDATES, row["means"], strict=True)
                }
            }
        panels.append({"rows": rows})
    return {"panels": panels}


def compare(docs, labels, records, second):
    captured = []

    def first(points, draws):
        assert points.shape == (168,) and draws.shape == (20000, 168)
        captured.append((points, draws))
        return simultaneous(points, draws)

    with patch.object(joint, "simultaneous", first):
        base = primary.compare(docs, labels, records, seal.SEEDS)
    assert len(captured) == 1
    original = ref(base)
    baseline = {}

    def combined(points, draws):
        p, d = captured[0]
        assert d.shape == draws.shape and p.shape == points.shape
        crit, bounds = simultaneous(
            np.concatenate([p, points]), np.column_stack([d, draws])
        )
        if bounds is None:
            return None, None
        assert len(bounds) == 336 and crit >= base["critical"] - 1e-12
        baseline.update(zip(base["tests"], bounds[:168].tolist(), strict=True))
        return crit, bounds[168:]

    panels, series = [], []
    with (
        patch.object(f, "changes", changes),
        patch.multiple(old, SEEDS=seal.SEEDS, METHODS=MODES),
        patch.object(joint, "simultaneous", combined),
    ):
        for i, (doc, y, record) in enumerate(zip(docs, labels, second, strict=True)):
            part, data = primary.evaluate(i, doc, y, record, original)
            panels.append(part)
            series.append(data)
        result = old.aggregate(panels, series)
    assert len(result["tests"]) == 168
    if baseline:
        for k, x in base["tests"].items():
            assert abs(baseline[k] - (x["mean"] - result["critical"] * x["se"])) < 1e-14
    return base, {"panels": panels, "primaryJointLower": baseline, **result}


def replay():
    src = f.ROOT / "rtm-autoresearch-4939-rollback-window.json"
    assert seal.sha(src) == CHECK
    example = json.loads(src.read_text())
    item, key, docs = old.trial.seal.load()
    _, _, labels = old.trial.outcomes(item, key)
    prior = json.loads((f.ROOT / "rtm-autoresearch-4908-clock-replay.json").read_text())
    with patch.object(f, "value", old.value):
        second = plans(docs)
        base, test = compare(docs, labels, prior["records"], second)
    errors = []
    for k, z in test["means"].items():
        actual = np.asarray(z["means"])
        saved = np.asarray(example["means"][k])[1, example["names"].index("confirmed")]
        errors.extend(abs(actual[:, 0] - saved[:3]))
        errors.extend(abs(actual[:, 6] - saved[3]))
        errors.extend(abs(actual[:, 8] - np.array(base["means"][k]["means"])[:, 0]))
    assert max(errors) < 1e-14 and len(test["primaryJointLower"]) == 168
    return {
        "archive": CHECK,
        "maxError": float(max(errors)),
        "schedules": f.SCHEDULES,
        "draws": 20000,
        "seeds": seal.SEEDS,
        "tests": 336,
        "primaryCritical": base["critical"],
        "jointCritical": test["critical"],
        "decisions": test["decisions"],
    }


def run(args):
    if args.replay:
        return replay()
    items, key, docs = seal.load()
    second = manifest(key, docs, args.create)
    if args.create or args.verify:
        return {"key": key, "supplement": seal.sha(PATH)}
    prior = primary.prior
    with patch.multiple(
        prior,
        seal=seal,
        panel=seal.panels,
        fresh=seal.domains,
        provider=seal.domains.provider,
    ):
        if args.acquire is not None:
            assert args.acquire == key
            signed = seal.panels.prior.previous.prev.timing.panel.signed
            signed.published([seal.SEAL, PATH, Path(__file__), *seal.paths()])
            prior.acquire(items, key)
            return {"acquired": key}
        head, files, labels = prior.outcomes(items, key)
    path = f.ROOT / "rtm-autoresearch-4920-odds-trial.json"
    main = json.loads(path.read_text())
    assert main["seal"] == key and main["publication"] == head
    assert main["sources"] == {str(k): v for k, v in files.items()}
    records = json.loads(seal.SEAL.read_text())["predictions"]
    base, result = compare(docs, labels, records, second)
    assert all(main[k] == v for k, v in base.items())
    return {
        "run": 4955,
        "registration": REG,
        "primary": seal.sha(path),
        "manifest": seal.sha(PATH),
        "publication": head,
        "jointTests": 336,
        "draws": 20000,
        "seeds": seal.SEEDS,
        "methods": MODES,
        "candidates": f.CANDIDATES,
        **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--create", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--acquire")
    if not __debug__:
        parser.error("Assertions required")
    torch.set_num_threads(1)
    print(
        json.dumps(run(parser.parse_args()), sort_keys=True, indent=2, allow_nan=False)
    )
