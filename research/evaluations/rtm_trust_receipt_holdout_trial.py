"""R1810. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_trust_receipt_commitment as seal
import torch

panel, score = seal.panel, seal.score
fresh = panel.fresh
provider = fresh.provider
repo = Path(__file__).resolve().parents[2]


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
                    if v >= 1805:
                        assert (
                            2 <= start <= 7 or 38 <= start <= 43
                        ) and 5 <= end - start <= 15
                    else:
                        assert 4 <= start <= 36 and 8 <= end - start <= 20
                    kind = 2 if provider.faulty_channel(split, g) else 1
                    phase[start:end] = kind
                    phase[end:] = kind + 2
                phases.append(phase)
    assert ids == panel.prev.panel.attempts(item) and np.shape(labels) == (32, 64)
    return np.asarray(labels), np.array(phases)


def acquire(items, key):
    head = panel.prev.timing.panel.signed.published([seal.SEAL, *seal.paths()])
    git = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--absolute-git-dir"], cwd=repo, text=True
        ).strip()
    )
    for item in items:
        v = item["version"]
        path = seal.target(v)
        if path.exists():
            decode(item, panel.b.fresh.read(path), key)
            continue
        records = {}
        with fresh.active(v):
            for run in (795, 796):
                provider.select_fixture(run)
                base = git / f"rtm-receipt-{v}-{run}"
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


def summarize(y, steps, p, extra, matched):
    assert y.shape == (256, 64) and steps.shape == (256, 7)
    assert (
        np.isin(y, [0, 1]).all()
        and (np.diff(steps, axis=1) > 0).all()
        and 0 <= steps.min() <= steps.max() < 64
    )
    labels = np.take_along_axis(y, steps, axis=1)
    counts = score.source.grade.score.draws()
    out = {}
    for phase, start in (("usual", 0), ("shifted", 128)):
        sl = slice(start, start + 128)
        out[phase] = {
            str(e): score.panel(
                u[:, :, sl], t[:, :, sl], labels[sl], e, matched[sl], counts
            )
            for e, u, t in zip(score.tool.RATES, p, extra, strict=True)
        }
    return out


def both(results, rate):
    assert set(results) == {"usual", "shifted"}
    return all(
        v[str(rate)]["vs"]["base_weight"]["bounds"][0] > 0 for v in results.values()
    )


def report(items, key, steps, p, extra):
    records, ys = {}, []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        arc = panel.b.fresh.read(path)
        ys.append(decode(item, arc, key)[0])
        records[str(v)] = {"publication": arc["publication"], "sha256": seal.sha(path)}
    assert len({r["publication"] for r in records.values()}) == 1
    matched = np.array([t["matched"] for t in items], dtype=bool).ravel()
    results = summarize(np.concatenate(ys), steps, p, extra, matched)
    return {
        "run": 1810,
        "seal": key,
        "source": records,
        "newTargets": 16384,
        "histories": 256,
        "distinctScoredEvents": 1792,
        "primary": "internal",
        "primaryRate": 0.1,
        "panels": results,
        "replicatesAtOne": both(results, 0.01),
        "bothPositiveAtTen": both(results, 0.1),
        "bothPositiveAtTwentyFive": both(results, 0.25),
        "pass": all(r["pass"] for v in results.values() for r in v.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire", metavar="COMMITMENT")
    parser.add_argument("--cohort", type=int, choices=panel.VERSIONS, action="append")
    args = parser.parse_args()
    if args.cohort:
        assert args.acquire and len(set(args.cohort)) == len(args.cohort)
    torch.set_num_threads(1)
    data = seal.load()
    if args.acquire:
        assert args.acquire == data[1]
        versions = set(args.cohort or panel.VERSIONS)
        acquire([item for item in data[0] if item["version"] in versions], data[1])
    else:
        print(json.dumps(report(*data), sort_keys=True, indent=2, allow_nan=False))
