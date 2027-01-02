"""R4120–4124. Verify the remote publication, collect signed targets and score."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_frozen_seal as seal
import rtm_carry_online_budget_trial as prior
import torch

panel = seal.panels
fresh = seal.domains
provider = fresh.provider
repo = seal.REPO
score = seal.score


def decode(item, arc, key):
    v = item["version"]
    assert arc["run"] == v and arc["seal"] == key
    assert len(arc["publication"]) == 40 and set(arc["outcomes"]) == {"795", "796"}
    ids, labels, phases = [], [], []
    with fresh.active(v):
        for run in (795, 796):
            provider.select_fixture(run)
            groups = item["data"]["groups"][str(run)]
            packets = arc["outcomes"][str(run)]
            assert len(packets) == len(groups) == 16
            for group in groups:
                meta, split, g = group["meta"], group["split"], group["group"]
                replies = packets[meta["name"]]
                ids.extend(p["receipt"]["attempt"] for p in replies)
                labels.append(
                    [
                        provider.verified_outcome(meta, row, p, key, split)
                        for row, p in zip(group["rows"], replies, strict=True)
                    ]
                )
                phase = np.zeros(64, int)
                if run == 795:
                    start, end, _ = provider.excursion(provider.domain(split), g)
                    if fresh.VERSIONS.index(v) % 8 >= 4:
                        assert (
                            2 <= start <= 7 or 38 <= start <= 43
                        ) and 5 <= end - start <= 15
                    else:
                        assert 4 <= start <= 36 and 8 <= end - start <= 20
                    kind = 2 if provider.faulty_channel(split, g) else 1
                    phase[start:end] = kind
                    phase[end:] = kind + 2
                phases.append(phase)
    assert ids == panel.prior.panel.attempts(item) and np.shape(labels) == (32, 64)
    return np.asarray(labels), np.array(phases)


def acquire(items, key):
    head = panel.prior.previous.prev.timing.panel.signed.published(
        [seal.SEAL, *seal.paths()]
    )
    git = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--absolute-git-dir"], cwd=repo, text=True
        ).strip()
    )
    for item in items:
        v = item["version"]
        path = seal.target(v)
        if path.exists():
            saved = panel.b.fresh.read(path)
            assert saved["publication"] == head
            decode(item, saved, key)
            continue
        records = {}
        with fresh.active(v):
            for run in (795, 796):
                provider.select_fixture(run)
                base = git / f"rtm-frozen-review-{v}-{run}"
                part = base.with_suffix(".json.gz")
                if not part.exists():
                    with base.with_suffix(".started").open("x") as f:
                        f.write(head + " " + key + "\n")
                    data = provider.outcomes_for(item["data"]["groups"][str(run)], key)
                    panel.b.fresh.write(
                        part, {"key": key, "head": head, "packets": data}
                    )
                raw = panel.b.fresh.read(part)
                assert raw["key"] == key and raw["head"] == head
                records[str(run)] = raw["packets"]
        arc = {"run": v, "seal": key, "publication": head, "outcomes": records}
        decode(item, arc, key)
        panel.b.fresh.write(path, arc)
        print(v, seal.sha(path), flush=True)


def outcomes(items, key):
    publications = set()
    sources = {}
    labels = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        arc = panel.b.fresh.read(path)
        publications.add(arc["publication"])
        labels.append(decode(item, arc, key))
        sources[v] = seal.sha(path)
    assert len(publications) == 1 and len(labels) == 32
    panels = []
    for i in range(0, 32, 8):
        y, phase = map(np.concatenate, zip(*labels[i : i + 8], strict=True))
        panels.append((y, prior.masks(y, phase, items[i : i + 8])))
    return publications.pop(), sources, panels


def report(items, key, docs):
    head, sources, panels = outcomes(items, key)
    results = [score.panel_scores(d, *p) for d, p in zip(docs, panels, strict=True)]
    return {
        "run": 4124,
        "requests": 65536,
        "histories": 1024,
        "publication": head,
        "seal": key,
        "sources": sources,
        "seeds": seal.SEEDS,
        "draws": 20000,
        **score.aggregate(results),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not __debug__:
        parser.error("Verification requires Python assertions")
    if not seal.SEAL.exists():
        parser.error("R4119 commitment required")
    data = seal.load()
    if args.acquire:
        assert args.acquire == data[1]
        acquire(data[0], data[1])
    else:
        print(json.dumps(report(*data), sort_keys=True, indent=2, allow_nan=False))
