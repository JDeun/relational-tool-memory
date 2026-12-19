"""R937–944. Publish matched paths before executing the two signed worlds."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_forecast_audit as signed
import rtm_twin_score as score
import torch

paths = score.paths
b, trial, twins, versions = paths.b, paths.trial, paths.twins, paths.versions
root = paths.prior.ROOT
manifest = root / "rtm-autoresearch-937-commitment.json"


def target(v):
    return root / f"rtm-autoresearch-{v}-twin-outcomes.json.gz"


def sources():
    files = [Path(__file__), *[Path(m.__file__) for m in (paths, twins, score)]]
    return signed.sources() | {p.name: b.decoder.sha256_file(p) for p in files}


def validate(doc):
    assert (
        doc["runs"] == list(versions)
        and paths.choices(doc["entries"]) == doc["selected"]
    )
    ids = []
    for v in versions:
        item = doc["entries"][str(v)]
        with twins.active(v):
            phase, attempts = paths.audit.phases(item["data"])
            assert trial.digest(attempts) == item["data"]["attempts"]
            np.testing.assert_array_equal(
                phase, [e["phase"] for e in doc["audit"][str(v)]]
            )
        ids.extend(attempts)
    assert (
        len(set(ids)) == len(ids) == 16384 and trial.digest(sorted(ids)) == doc["ids"]
    )
    at = paths.paired(doc)
    assert not at[:, 16:, 2].any()
    return {
        "runs": list(versions),
        "sha256": b.decoder.sha256_file(paths.archive),
        "inputs": trial.digest(doc),
        "ids": doc["ids"],
        "sources": sources(),
        "choice": trial.digest(doc["selected"]),
    }


def lock():
    assert not manifest.exists() and not any(target(v).exists() for v in versions)
    doc = b.fresh.read(paths.archive)
    item = validate(doc)
    seal = trial.digest(item)
    with manifest.open("x") as stream:
        json.dump({"commitment": seal, "data": item}, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(seal, flush=True)


def published():
    doc = b.fresh.read(paths.archive)
    item = validate(doc)
    seal = trial.digest(item)
    assert json.loads(manifest.read_bytes()) == {"commitment": seal, "data": item}
    return doc, seal


def check_head():
    repo = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    head = git("rev-parse", "HEAD")
    ref = "refs/heads/research/rtm-cross-backbone-evaluation"
    assert (
        git("remote", "get-url", "origin")
        == "https://github.com/JDeun/relational-tool-memory.git"
    )
    assert git("ls-remote", "origin", ref).split() == [head, ref]
    for f in (
        manifest,
        paths.archive,
        Path(__file__),
        Path(paths.__file__),
        Path(score.__file__),
        Path(twins.__file__),
    ):
        rel = str(f.resolve().relative_to(repo))
        assert git("rev-parse", f"{head}:{rel}") == git("hash-object", rel)
    assert not git(
        "diff", "--name-only", "HEAD", "--", "research/evaluations", "research/runtime"
    )
    return head


def acquire(requested, key, folder):
    doc, seal = published()
    assert key == seal and len(requested) == len(set(requested))
    head = check_head()
    for v in requested:
        path = target(v)
        assert not path.exists()
        entry = doc["entries"][str(v)]
        with (folder / f"r{v}.started").open("x") as stream:
            stream.write(head + " " + key + "\n")
        with twins.active(v):
            observed = b.decoder.excursion.outcomes(
                entry, key, paths.audit.signed.study.study.RUNS
            )
        arc = {"run": v, "seal": key, "outcomes": observed, "publication": head}
        b.fresh.write(path, arc)
        signed.decode(v, entry, arc, key, twins.active)
        print(v, b.decoder.sha256_file(path), flush=True)


def report():
    doc, key = published()
    ys, ids, sha = [], [], {}
    for v in versions:
        entry = doc["entries"][str(v)]
        arc = b.fresh.read(target(v))
        y, _, attempts = signed.decode(v, entry, arc, key, twins.active)
        ys.append(y)
        ids.extend(attempts)
        sha[str(v)] = b.decoder.sha256_file(target(v))
    assert (
        len(ids) == len(set(ids)) == 16384 and trial.digest(sorted(ids)) == doc["ids"]
    )
    assert paths.history_ids().isdisjoint(ids)
    y = np.asarray(ys).reshape(2, 4, 32, 64).swapaxes(0, 1)
    return {
        "runs": list(versions),
        "commitment": key,
        "outcomes": sha,
        "newTargets": len(ids),
        "matchedPairs": 8192,
        "dynamicPairs": 4096,
        "stablePairs": 4096,
        **score.evaluate(doc, y),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--lock", action="store_true")
    group.add_argument("--cohorts", nargs="+", type=int, choices=versions)
    group.add_argument("--score", action="store_true")
    parser.add_argument("--published")
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.lock:
        lock()
    elif args.cohorts:
        acquire(args.cohorts, args.published, args.folder)
    else:
        b.decoder.print_report(report())
