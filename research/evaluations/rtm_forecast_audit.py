"""R932–935. Reconstruct three paired readouts and bind signed targets to one public ballot."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rtm_recheck_transfer_bundle as bundle
import rtm_recheck_transfer_read as reader
import torch

inputs, internal, b, trial = bundle.inputs, bundle.internal, bundle.b, bundle.trial
transfer, versions, models = inputs.transfer, inputs.VERSIONS, bundle.MODELS
audit = inputs.old.audit
check = inputs.learn.score.check
root = inputs.ROOT
manifest = root / "rtm-autoresearch-932-commitment.json"
observations = "8576e4f05cbb7ed7ea9fbb84fb48b5660f5da857facf5568cdb0059ddcf6041b"
reference = (
    "first",
    "last",
    "trainingPair",
    "value",
    "cause",
    "uncertainty",
    "disagreement",
)
controls = (*reference, "linear", "bilinear", "low", "high", "worst", "early", "split")


def sources():
    modules = (
        bundle,
        reader,
        inputs,
        internal,
        internal.train,
        transfer,
        inputs.split,
        inputs.early,
        inputs.r,
        inputs.old,
        inputs.learn.model,
        check.phases,
    )
    paths = [Path(__file__), *[Path(m.__file__) for m in modules]]
    return inputs.old.sources() | {p.name: b.decoder.sha256_file(p) for p in paths}


def raw(run, model):
    return root / f"rtm-autoresearch-{run}-{model}.json.gz"


def target(v):
    return root / f"rtm-autoresearch-{v}-recheck-outcomes.json.gz"


def forecast(cells, idx):
    assert len(idx) == len(cells) == 128
    assert all(type(i) is int and 0 <= i < 28 for i in idx)
    out = np.asarray([row["p"][i] for row, i in zip(cells, idx, strict=True)])
    assert (
        out.shape == (128, 64)
        and np.isfinite(out).all()
        and 0 <= out.min() <= out.max() <= 1
    )
    return out


def ballot(doc, held):
    assert trial.digest(doc) == observations and set(doc["controls"]) == set(controls)
    with TemporaryDirectory() as tmp:
        for model in models:
            shutil.copyfile(raw(922, model), Path(tmp) / f"r922-{model}.json.gz")
        data = bundle.prepare(Path(tmp), doc, held)
    key = trial.digest(data)
    choices = dict(doc["controls"])
    meta = {}
    for model in models:
        proof = b.fresh.read(raw(932, model))
        choices[model], meta[model] = bundle.verify(proof, model, key, held["margin"])
    cells = inputs.rows(doc["entries"])
    return {
        "runs": list(versions),
        "sources": sources(),
        "observations": observations,
        "attempts": doc["attemptDigest"],
        "bundle": key,
        "models": meta,
        "raw": {
            raw(n, k).name: b.decoder.sha256_file(raw(n, k))
            for n in (922, 932)
            for k in models
        },
        "choices": choices,
        "forecasts": {
            k: trial.digest(forecast(cells, v).tolist()) for k, v in choices.items()
        },
    }


def lock():
    assert not manifest.exists() and not any(target(v).exists() for v in versions)
    doc, held = inputs.read()
    value = ballot(doc, held)
    key = trial.digest(value)
    with manifest.open("x") as stream:
        json.dump(
            {"commitment": key, "ballot": value}, stream, sort_keys=True, indent=2
        )
        stream.write("\n")
    print(key, flush=True)


def verified():
    frozen = json.loads(manifest.read_bytes())
    doc, held = inputs.read()
    value = ballot(doc, held)
    assert frozen == {"commitment": trial.digest(value), "ballot": value}
    return doc, value, frozen["commitment"]


def publication():
    # Refuse local-only forecasts, altered sources, and target acquisition on stale heads.
    repo = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    branch = "refs/heads/research/rtm-cross-backbone-evaluation"
    assert (
        git("remote", "get-url", "origin")
        == "https://github.com/JDeun/relational-tool-memory.git"
    )
    head = git("rev-parse", "HEAD")
    assert git("ls-remote", "origin", branch).split() == [head, branch]
    files = [inputs.PATH, manifest, *[raw(n, m) for n in (922, 932) for m in models]]
    names = [str(f.resolve().relative_to(repo)) for f in files]
    git("ls-files", "--error-unmatch", "--", *names)
    assert not git(
        "diff",
        "--name-only",
        "HEAD",
        "--",
        "research/evaluations",
        "research/runtime",
        "research/results",
    )
    return head


def decode(v, entry, arc, key, context=transfer.active):
    assert arc["run"] == v and arc["seal"] == key
    with context(v):
        y = audit.signed.study.run.outcomes(arc | {"sealed": entry})
        phase, ids = audit.phases(entry["data"])
    assert y.shape == phase.shape == (32, 64) and np.isin(y, [0, 1]).all()
    assert trial.digest(ids) == entry["data"]["attempts"]
    return y, phase, ids


def acquire(v, published):
    doc, _, key = verified()
    assert published == key and not target(v).exists()
    entry = doc["entries"][str(v)]
    head = publication()
    with target(v).with_suffix(".started").open("x") as stream:
        stream.write(head + " " + key + "\n")
    with transfer.active(v):
        result = b.decoder.excursion.outcomes(entry, key, audit.signed.study.study.RUNS)
    arc = {"run": v, "seal": key, "outcomes": result, "publication": head}
    b.fresh.write(target(v), arc)
    decode(v, entry, arc, key)
    print(v, b.decoder.sha256_file(target(v)), flush=True)


def evaluate(cells, choice, y, novel, matched, phase):
    assert set(choice) == {*controls, *models}
    assert y.shape == phase.shape == (128, 64) and np.isin(y, [0, 1]).all()
    assert (
        novel.shape == matched.shape == (128,) and novel.dtype == matched.dtype == bool
    )
    assert 0 < novel.sum() < 128 and matched.sum() == 64
    assert set(np.unique(phase)) == set(range(len(check.phases.NAMES)))
    p = np.array([v["p"] for v in cells])
    assert p.shape == (128, 28, 64) and 0 <= p.min() <= p.max() <= 1
    errors = {"random": ((p - y[:, None, :]) ** 2).mean(1)}
    for k in ("none", "all"):
        f = np.array([v[k] for v in cells])
        assert f.shape == y.shape and 0 <= f.min() <= f.max() <= 1
        errors[k] = (f - y) ** 2
    for k, idx in choice.items():
        errors[k] = (forecast(cells, idx) - y) ** 2
    scores = {k: float(v.mean()) for k, v in errors.items()}
    best = min((*controls, "random"), key=scores.__getitem__)

    def compare(k, ref):
        d = errors[ref] - errors[k]
        row = check.compare(d)
        row.update(
            novel=float(d[novel].mean()),
            matched=float(d[matched].mean()),
            unmatched=float(d[~matched].mean()),
            byPhase={
                name: float(d[phase == j].mean())
                for j, name in enumerate(check.phases.NAMES)
            },
        )
        return row

    results = {}
    for k in models:
        removed = compare(k, "value")
        strongest = compare(k, best)
        changes = sum(a != c for a, c in zip(choice[k], choice["value"], strict=True))
        results[k] = {
            "changes": changes,
            "vsRemoved": removed,
            "vsBest": strongest,
            "pass": strongest["gain"] >= 0.0005
            and removed["bounds"][0] > 0
            and removed["novel"] >= 0,
        }
    baseline = {k: compare("value", k) for k in ("none", "random", "all")}

    def replication(k):
        row = baseline[k]
        return row["gain"] >= 0.0005 and row["bounds"][0] > 0 and row["novel"] >= 0

    return {
        "brier": scores,
        "bestDirect": best,
        "models": results,
        "pass": all(v["pass"] for v in results.values()),
        "value": baseline,
        "vsNoCheckPass": replication("none"),
        "equalBudgetPass": replication("random")
        and all(scores["value"] < scores[k] for k in reference if k != "value"),
        "withinEight": baseline["all"]["gain"] >= -0.0005,
    }


def report():
    doc, value, key = verified()
    ids, ys, phases, novel, matched, hashes = [], [], [], [], [], {}
    for v in versions:
        entry = doc["entries"][str(v)]
        arc = b.fresh.read(target(v))
        y, phase, attempts = decode(v, entry, arc, key)
        ys.extend(y)
        phases.extend(phase)
        ids.extend(attempts)
        novel.extend(entry["data"]["novel"])
        matched.extend(entry["matched"])
        hashes[str(v)] = b.decoder.sha256_file(target(v))
    assert len(ids) == len(set(ids)) == 8192 and value["attempts"] == trial.digest(
        sorted(ids)
    )
    result = evaluate(
        inputs.rows(doc["entries"]),
        value["choices"],
        np.asarray(ys),
        np.asarray(novel, bool),
        np.asarray(matched, bool),
        np.asarray(phases),
    )
    return {
        "runs": list(versions),
        "commitment": key,
        "outcomes": hashes,
        "priorUnique": 53504,
        "newTargets": 8192,
        "totalUnique": 61696,
        **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--lock", action="store_true")
    group.add_argument("--cohort", type=int, choices=versions)
    group.add_argument("--score", action="store_true")
    parser.add_argument("--published")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.lock:
        lock()
    elif args.cohort:
        acquire(args.cohort, args.published)
    else:
        b.decoder.print_report(report())
