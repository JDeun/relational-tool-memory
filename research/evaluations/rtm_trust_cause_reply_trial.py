"""R1725. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_trust_cause_reply_commitment as seal
import torch

panel, grade = seal.panel, seal.grade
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
                    if v >= 1720:
                        assert (
                            2 <= start <= 7 or 38 <= start <= 43
                        ) and 5 <= end - start <= 15
                    else:
                        assert 4 <= start <= 36 and 8 <= end - start <= 20
                    kind = 2 if provider.faulty_channel(split, g) else 1
                    phase[start:end] = kind
                    phase[end:] = kind + 2
                phases.append(phase)
    assert ids == panel.panel.attempts(item) and np.shape(labels) == (32, 64)
    return np.asarray(labels), np.array(phases)


def acquire(items, key):
    head = panel.timing.panel.signed.published([seal.SEAL, *seal.paths()])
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
                base = git / f"rtm-reply-{v}-{run}"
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


def report(items, key, n, fixed, policy):
    records, decoded = {}, []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        arc = panel.b.fresh.read(path)
        decoded.append(decode(item, arc, key))
        records[str(v)] = {"publication": arc["publication"], "sha256": seal.sha(path)}
    assert len({r["publication"] for r in records.values()}) == 1
    counts = grade.prev.previous.old.earlier.score.draws()
    results = {}
    for label, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        y, phase = map(np.stack, zip(*decoded[sl], strict=True))
        valid = np.array([e["matched"] for e in items[sl]], bool)
        assert (valid.reshape(4, 2, 16).sum(2) == 8).all()
        novel = np.array([e["data"]["novel"] for e in items[sl]], bool).reshape(
            4, 32, -1
        )[..., 0]
        p = {k: v[:, sl] for k, v in fixed.items()}
        policies = {k: v[:, :, sl] for k, v in policy.items()}
        rows = {r: grade.losses(p, policies, n[sl], y, r) for r in grade.RATES}
        mix = {k: sum(rows[r][k] for r in seal.hist.REGIMES) / 2 for k in rows[0.0]}
        out = {
            f"{r:g}": grade.summarize(a, phase, valid, novel, counts)
            for r, a in rows.items()
        }
        out["mixture"] = grade.summarize(mix, phase, valid, novel, counts)
        results[label] = out
    return {
        "run": 1725,
        "seal": key,
        "newTargets": 16384,
        "source": records,
        "primary": "mixture",
        "panels": results,
        "updateReplicated": all(
            v["mixture"]["updateVsFixed"]["bounds"][0] > 0 for v in results.values()
        ),
        "pass": all(v["mixture"]["pass"] for v in results.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire", metavar="COMMITMENT")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = seal.load()
    if args.acquire:
        assert args.acquire == data[1]
        acquire(*data[:2])
    else:
        print(json.dumps(report(*data), sort_keys=True, indent=2, allow_nan=False))
