"""R848–851. Publish all four forecasts before querying any target."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_bilinear as control
import rtm_pair_confirm as trial
import rtm_pair_confirm_infer as infer
import rtm_pair_drift as drift
import torch

b, ROOT, study = trial.b, trial.ROOT, trial.study
pair = drift.cal.pair
digest = study.digest
PREFIX = ROOT / "rtm-autoresearch-848"
ARCHIVE = Path(f"{PREFIX}-forecasts.json.gz")
MANIFEST = Path(f"{PREFIX}-commitment.json")


def sources():
    files = [
        Path(__file__),
        Path(__file__).with_name("rtm_pair_replication.py"),
        Path(__file__).with_name("rtm_pair_confirm_score.py"),
    ]
    files.extend(
        Path(m.__file__)
        for m in (
            control,
            trial,
            infer,
            infer.train,
            infer.write,
            drift,
            drift.cal,
            drift.cal.signal,
            pair,
            trial.update,
            study,
            study.check,
            study.veto,
            *trial.COHORTS.values(),
        )
    )
    return study.run.sources() | {p.name: b.decoder.sha256_file(p) for p in files}


def forecasts(v, weights, data):
    row, raw, flags = trial.features(v, weights, data)
    prior, off, on, support = pair.branches(raw)
    checked = np.where(flags[:, :, None, :], on, off)
    np.testing.assert_array_equal(flags, np.tile([[1, 1], [1, 0], [0, 1], [0, 0]], (32, 1, 1)))
    pairs = np.stack(pair.align(prior, off, on, support, checked))
    assert pairs.shape == (2, 4, 32, 2, 2, 8)
    return row, pairs.tolist()


def direct(batch):
    coefs = json.loads((ROOT / "rtm-autoresearch-841-bilinear.json").read_bytes())["matrix"]
    linear = [m["matrices"]["direct"] for m in batch["frozen"].values()]
    assert linear[0] == linear[1]
    m, d = infer.train.tensors(batch["sets"], "cpu")
    z = torch.zeros(8, 8)
    return {
        "base": infer.train.direct(m, d, z).tolist(),
        "prior": infer.train.direct(m, d, z, False).tolist(),
        "linear": infer.train.direct(m, d, torch.tensor(linear[0])).tolist(),
        "bilinear": control.direct(m, d, torch.tensor(coefs)).tolist(),
    }


def verify(s, weights):
    assert s["sources"] == sources() and s["weights"] == weights.digest
    batch = s["batch"]
    assert batch["frozen"] == trial.frozen()
    for arm, values in direct(batch).items():
        np.testing.assert_allclose(s["direct"][arm], values, rtol=0, atol=2e-7)
    assert len(batch["sets"]) == 4
    ids = set()
    for v, row in zip(trial.COHORTS, batch["sets"], strict=True):
        entry = s["entries"][str(v)]
        data = entry["data"]
        with trial.active(v):
            rebuilt = study.study.collect(weights, data["groups"])
            assert rebuilt["attempts"] == data["attempts"] and rebuilt["novel"] == data["novel"]
            np.testing.assert_allclose(rebuilt["traces"], data["traces"], rtol=0, atol=1e-10)
        ids.update(
            r["query"]["attempt"] for scopes in data["groups"].values() for group in scopes for r in group["rows"]
        )
        new, pairs = forecasts(v, weights, data)
        assert new["version"] == row["version"] and new["novel"] == row["novel"]
        np.testing.assert_allclose(new["x"], row["x"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(pairs, entry["pairs"], rtol=0, atol=1e-10)
    assert len(ids) == 8192
    historical = pair.audit.historical()
    for v in trial.update.TEST:
        old = trial.update.read(v)
        historical.update(r["receipt"]["attempt"] for rows in old["outcomes"].values() for r in rows)
    assert len(historical) == 28928 and historical.isdisjoint(ids)
    for k in trial.MODELS:
        proof = s["models"][k]
        assert proof["model"] == k and proof["inputs"] == digest(batch)
        p = {name: np.asarray(z) for name, z in proof["predictions"].items()}
        assert all(z.shape == (1024,) and np.isfinite(z).all() and z.min() >= 0 and z.max() <= 1 for z in p.values())
        for name in ("prior", "base"):
            np.testing.assert_allclose(p[name], s["direct"][name], atol=2e-7, rtol=0)
        np.testing.assert_allclose(
            np.clip(p["base"] + p["internal"] - p["frozen"], 0, 1), p["anchored"], rtol=0, atol=1e-7
        )


def seal(folder, weights):
    batch = b.fresh.read(folder / "r848.json.gz")
    models = {name: b.fresh.read(folder / f"r848-{name}.json.gz") for name in trial.MODELS}
    entries = {}
    for v in trial.COHORTS:
        data = b.fresh.read(folder / f"r{v}-unlabelled.json.gz")
        entries[str(v)] = {"data": data, "pairs": forecasts(v, weights, data)[1]}
    s = {
        "sources": sources(),
        "weights": weights.digest,
        "batch": batch,
        "models": models,
        "entries": entries,
        "direct": direct(batch),
    }
    verify(s, weights)
    b.fresh.write(ARCHIVE, s)
    b.decoder.print_report(
        {
            "runs": list(trial.COHORTS),
            "commitment": digest(s),
            "priorUnique": 28928,
            "freshUnique": 8192,
            "sources": s["sources"],
            "attempts": {k: d["data"]["attempts"] for k, d in entries.items()},
            "modelInputs": digest(batch),
            "archive": b.decoder.sha256_file(ARCHIVE),
            "models": digest(models),
            "direct": digest(s["direct"]),
        }
    )


def published():
    report = json.loads(MANIFEST.read_bytes())
    assert report["archive"] == b.decoder.sha256_file(ARCHIVE)
    s = b.fresh.read(ARCHIVE)
    assert digest(s) == report["commitment"] and report["sources"] == s["sources"] == sources()
    assert report["models"] == digest(s["models"]) and report["direct"] == digest(s["direct"])
    return s, report["commitment"]


def outcome_path(v):
    return ROOT / f"rtm-autoresearch-{v}-confirm-outcomes.json.gz"


def execute(v, expected):
    s, key = published()
    assert expected == key
    path = outcome_path(v)
    assert not path.exists()
    entry = s["entries"][str(v)]
    with trial.active(v):
        packets = b.decoder.excursion.outcomes(entry, key, study.study.RUNS)
        result = {"seal": key, "run": v, "outcomes": packets}
        b.fresh.write(path, result)
        assert study.run.outcomes(result | {"sealed": entry}).shape == (32, 64)
    print(v, key, b.decoder.sha256_file(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--published")
    parser.add_argument("--cohort", type=int, choices=tuple(trial.COHORTS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.cohort:
        execute(args.cohort, args.published)
    else:
        seal(args.folder, b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS))
