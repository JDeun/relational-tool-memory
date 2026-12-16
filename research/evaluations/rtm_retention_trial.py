"""R949. Commit forecasts before requesting any signed outcomes."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_retention_forecasts as plan
import rtm_retention_score as score
import torch

rep, b, trial, provider = plan.rep, plan.b, plan.trial, plan.provider
root, versions = plan.run.root, plan.versions
manifest = root / "rtm-autoresearch-949-commitment.json"
files = [
    Path(__file__),
    *[Path(m.__file__) for m in (rep, plan, score, plan.credit, plan.select)],
]


def target(v):
    return root / f"rtm-autoresearch-{v}-retention-outcomes.json.gz"


def load(lock=False):
    doc = b.fresh.read(plan.archive)
    ids = plan.validate(doc["entries"])
    assert doc["ids"] == trial.digest(sorted(ids))
    item = {
        "timing965": trial.digest(
            [
                score.timing_controls(np.asarray(c["p"])).tolist()
                for v in versions
                for c in doc["entries"][str(v)]["cells"]
            ]
        ),
        "runs": list(versions),
        "inputs": trial.digest(doc),
        "ids": doc["ids"],
        "sha256": b.decoder.sha256_file(plan.archive),
        "sources": plan.run.sources()
        | {p.name: b.decoder.sha256_file(p) for p in files},
    }
    key = trial.digest(item)
    seal = {"commitment": key, "data": item}
    if lock:
        assert not any(target(v).exists() for v in versions)
        assert plan.history().isdisjoint(ids)
        with manifest.open("x") as stream:
            json.dump(seal, stream, sort_keys=True, indent=2)
            stream.write("\n")
    assert json.loads(manifest.read_bytes()) == seal
    return doc["entries"], key


def decode(v, item, key, arc):
    assert arc["run"] == v and arc["seal"] == key and len(arc["outcomes"]) == 16
    assert len(arc["publication"]) == 40
    labels = []
    with rep.active(v):
        for s in item["data"]["groups"]["795"]:
            meta = s["meta"]
            packets = arc["outcomes"][meta["name"]]
            labels.append(
                [
                    provider.verified_outcome(meta, row, p, key, s["split"])
                    for row, p in zip(s["rows"], packets, strict=True)
                ]
            )
    assert np.shape(labels) == (16, 64)
    return labels


def publication():
    head = plan.run.check_head()
    repo = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    for p in [manifest, plan.archive, *files]:
        rel = str(p.resolve().relative_to(repo))
        assert git("rev-parse", f"{head}:{rel}") == git("hash-object", rel)
    return head


def acquire(requested, published, folder):
    entries, key = load()
    assert key == published and len(set(requested)) == len(requested)
    head = publication()
    for v in requested:
        path = target(v)
        assert not path.exists()
        item = entries[str(v)]
        with (folder / f"r{v}.started").open("x") as stream:
            stream.write(head + " " + key + "\n")
        with rep.active(v):
            observed = provider.outcomes_for(item["data"]["groups"]["795"], key)
        arc = {"run": v, "seal": key, "outcomes": observed, "publication": head}
        b.fresh.write(path, arc)
        decode(v, item, key, arc)
        print(v, b.decoder.sha256_file(path), flush=True)


def report():
    entries, key = load()
    y, phase, sha, heads = [], [], {}, set()
    assert plan.history().isdisjoint(plan.validate(entries))
    for v in versions:
        item = entries[str(v)]
        arc = b.fresh.read(target(v))
        y.append(decode(v, item, key, arc))
        heads.add(arc["publication"])
        phase.append(plan.phases(v, item))
        sha[str(v)] = b.decoder.sha256_file(target(v))
    return {
        "runs": list(versions),
        "outcomes": sha,
        "commitment": key,
        "publication": sorted(heads),
        "newTargets": 16384,
        "pairedSteps": 8192,
        "pairedEnvironments": 128,
        **score.evaluate(entries, versions, y, phase),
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
        print(load(True)[1], flush=True)
    elif args.cohorts:
        acquire(args.cohorts, args.published, args.folder)
    else:
        b.decoder.print_report(report())
