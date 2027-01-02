"""R886–889. Commit every arm before obtaining any held outcome."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_blind_infer as infer
import rtm_pair_blind_inputs as inputs
import rtm_pair_intervene as choice
import torch

periods, blind, b, ROOT = inputs.periods, inputs.blind, inputs.b, inputs.ROOT
signed = periods.signed
digest = signed.digest
ARCHIVE = ROOT / "rtm-autoresearch-886-forecasts.json.gz"
MANIFEST = ROOT / "rtm-autoresearch-886-commitment.json"


def sources():
    files = [Path(__file__), Path(__file__).with_name("rtm_pair_blind_score.py")]
    files.extend(
        Path(m.__file__)
        for m in (
            blind,
            inputs,
            infer,
            choice,
            choice.selection,
            periods,
            periods.audit,
            periods.recent,
            periods.trial,
            periods.trial.task,
            periods.trial.repeated,
            periods.recent.decay,
        )
    )
    return signed.sources() | {p.name: b.decoder.sha256_file(p) for p in files}


def observations(archive):
    return {
        k: np.concatenate([np.asarray(archive["entries"][str(v)]["observation"][k]) for v in inputs.VERSIONS])
        for k in ("truth", "prior", "drop", "use", "checked")
    }


def verify_data(archive):
    assert archive["versions"] == list(inputs.VERSIONS) and archive["seed"] == inputs.SEED
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    assert weights.digest == archive["weights"]
    rng = np.random.Generator(np.random.PCG64(inputs.SEED))
    for v, row in zip(inputs.VERSIONS, archive["sets"], strict=True):
        entry = archive["entries"][str(v)]
        r, obs = inputs.collect_inputs(weights, v, entry["data"], rng, verify=True)
        assert set(row) == {"version", "x"} and row["version"] == r["version"]
        np.testing.assert_allclose(row["x"], r["x"], rtol=0, atol=1e-12)
        expected = entry["observation"]
        assert digest(obs["histories"]) == digest(expected["histories"])
        for k in ("truth", "prior", "drop", "use", "checked"):
            np.testing.assert_allclose(obs[k], expected[k], rtol=0, atol=1e-12)
    assert archive["fresh"] == digest(inputs.attempt_ids(archive["entries"]))


def direct(sets):
    # Fit the two deterministic controls only on the original training set.
    earlier = b.fresh.read(ROOT / "rtm-autoresearch-877-inputs.json.gz")
    controls = periods.audit.controls(earlier["sets"][:4] + sets, symmetric=False)
    raw = np.asarray([d["x"] for d in sets]).reshape(1024, 16)
    return {"base": 2 * raw[:, 9::2].sum(-1), "prior": 2 * raw[:, 1:8:2].sum(-1), **controls}


def policy(sets, direct_values, models):
    base = np.asarray(direct_values["base"]).reshape(128, 8)
    pred = {k: np.asarray(v).reshape(128, 8) for k, v in direct_values.items() if k != "prior"}
    for name in inputs.MODELS:
        proof = models[name]
        p = {k: np.asarray(v) for k, v in proof["predictions"].items()}
        assert name == proof["model"]
        for key in ("prior", "base"):
            np.testing.assert_allclose(p[key], direct_values[key], rtol=0, atol=2e-7)
        assert all(v.shape == (1024,) and v.min() >= 0 and v.max() <= 1 for v in p.values())
        np.testing.assert_allclose(
            p["anchored"], (p["base"] + (p["internal"] - p["frozen"])).clip(0, 1), atol=2e-7, rtol=0
        )
        np.testing.assert_array_equal(p["base"], p["removed"])
        if "native" in pred:
            np.testing.assert_array_equal(pred["native"], p["base"].reshape(128, 8))
        pred["native"] = p["base"].reshape(128, 8)
        pred[name] = p["anchored"].reshape(128, 8)
        pred[name + "Removed"] = p["removed"].reshape(128, 8)
    pred["base"] = pred.pop("native")
    np.testing.assert_allclose(pred["base"], base, atol=2e-7, rtol=0)
    first = np.asarray([d["x"] for d in sets]).reshape(128, 8, 16)[:, 0]
    scores = choice.scores(first, {k: v[:, 0] for k, v in pred.items()})
    weights = {k: choice.selection.allocate(v.reshape(4, 32)).ravel() for k, v in scores.items()}
    for name in inputs.MODELS:
        np.testing.assert_array_equal(weights[name + "Removed"], weights["uniform"])
    return {k: v.tolist() for k, v in weights.items()}


def validate(s, deep=True):
    assert s["sources"] == sources() and s["frozen"] == inputs.frozen()
    if deep:
        verify_data(s)
    source = {"sets": s["sets"], "frozen": s["frozen"]}
    assert all(v["inputs"] == digest(source) for v in s["models"].values())
    d = direct(s["sets"])
    for k, v in d.items():
        np.testing.assert_allclose(s["direct"][k], v, rtol=0, atol=1e-7)
    assert s["policies"] == policy(s["sets"], s["direct"], s["models"])
    a = observations(s)
    assert a["truth"].reshape(4, 4, 8).sum(-1).tolist() == [[4] * 4] * 4
    np.testing.assert_array_equal(a["checked"], np.where(a["truth"][:, None], a["use"], a["drop"]))
    x = np.asarray([r["x"] for r in s["sets"]]).reshape(128, 8, 16)
    _, off, on, base = choice.decode(x)
    for calculated, expected in ((off, a["drop"]), (on, a["use"]), (base.ravel(), d["base"])):
        np.testing.assert_allclose(calculated, expected, atol=1e-12, rtol=0)


def seal(folder):
    assert not ARCHIVE.exists() and not MANIFEST.exists()
    s = b.fresh.read(folder / "r886-archive.json.gz")
    batch = b.fresh.read(folder / "r886.json.gz")
    assert batch["sets"] == s["sets"]
    s["frozen"] = batch["frozen"]
    s["models"] = {m: b.fresh.read(folder / f"r886-{m}.json.gz") for m in inputs.MODELS}
    s["direct"] = {k: v.tolist() for k, v in direct(s["sets"]).items()}
    s["policies"] = policy(s["sets"], s["direct"], s["models"])
    s["sources"] = sources()
    validate(s)
    b.fresh.write(ARCHIVE, s)
    record = {
        "runs": s["versions"],
        "commitment": digest(s),
        "priorUnique": 37120,
        "freshUnique": 8192,
        "archive": b.decoder.sha256_file(ARCHIVE),
        "sources": s["sources"],
        "inputDigest": digest(batch),
        "policies": digest(s["policies"]),
        "models": digest(s["models"]),
    }
    MANIFEST.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    print(record["commitment"], flush=True)


def published():
    record = json.loads(MANIFEST.read_bytes())
    assert b.decoder.sha256_file(ARCHIVE) == record["archive"]
    s = b.fresh.read(ARCHIVE)
    assert record["commitment"] == digest(s)
    assert s["sources"] == record["sources"] == sources()
    assert record["models"] == digest(s["models"]) and record["policies"] == digest(s["policies"])
    assert record["inputDigest"] == digest({"sets": s["sets"], "frozen": s["frozen"]})
    return s, record["commitment"]


def outcome_path(v):
    return ROOT / f"rtm-autoresearch-{v}-blind-outcomes.json.gz"


def execute(v, expected):
    s, key = published()
    assert expected == key
    path = outcome_path(v)
    assert not path.exists()
    entry = s["entries"][str(v)]
    with blind.active(v):
        packets = b.decoder.excursion.outcomes(entry, key, signed.study.study.RUNS)
        result = {"seal": key, "run": v, "outcomes": packets}
        b.fresh.write(path, result)
        assert signed.study.run.outcomes(result | {"sealed": entry}).shape == (32, 64)
    print(v, key, b.decoder.sha256_file(path), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path)
    p.add_argument("--published")
    p.add_argument("--cohort", type=int, choices=inputs.VERSIONS)
    p.add_argument("--verify-inputs", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.verify_inputs:
        verify_data(b.fresh.read(args.folder / "r886-archive.json.gz"))
        print("Non-target inputs verified.")
    elif args.cohort:
        execute(args.cohort, args.published)
    else:
        seal(args.folder)
