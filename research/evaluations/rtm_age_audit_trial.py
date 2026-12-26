"""R1085–92. Issue a single signed target per frozen request after publication."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_age_audit_evaluate as score
import rtm_age_audit_seal as seal
import torch

panel, b = seal.plan.panel, seal.b
fresh = seal.plan.fresh
provider = fresh.provider
repo = Path(__file__).resolve().parents[2]


def publication():
    return seal.signed.published([seal.SEAL, *seal.paths()])


def decode(v, item, arc, key):
    assert arc["run"] == v == item["version"] and arc["seal"] == key
    assert len(arc["publication"]) == 40 and set(arc["outcomes"]) == {"795", "796"}
    ids, labels, phases = [], [], []
    with fresh.active(v):
        for run in (795, 796):
            provider.select_fixture(run)
            part = arc["outcomes"][str(run)]
            assert len(part) == 16
            for group in item["data"]["groups"][str(run)]:
                meta = group["meta"]
                packets = part[meta["name"]]
                split, g = group["split"], group["group"]
                ids.extend(p["receipt"]["attempt"] for p in packets)
                labels.append(
                    [
                        provider.verified_outcome(meta, row, p, key, split)
                        for row, p in zip(group["rows"], packets, strict=True)
                    ]
                )
                phase = np.zeros(64, int)
                if run == 795:
                    start, end, _ = provider.excursion(provider.domain(split), g)
                    if v >= 1089:
                        assert (
                            2 <= start <= 7 or 38 <= start <= 43
                        ) and 5 <= end - start <= 15
                    else:
                        assert 4 <= start <= 36 and 8 <= end - start <= 20
                    kind = 2 if provider.faulty_channel(split, g) else 1
                    phase[start:end] = kind
                    phase[end:] = kind + 2
                phases.append(phase)
    assert ids == panel.attempts(item) and np.shape(labels) == (32, 64)
    return np.asarray(labels), np.array(phases)


def acquire(key):
    items, _, expected = seal.load()
    assert key == expected
    head = publication()
    for item in items:
        v = item["version"]
        path = seal.target(v)
        if path.exists():
            decode(v, item, b.fresh.read(path), key)
            continue
        marker = (
            Path(
                subprocess.check_output(
                    ["git", "rev-parse", "--absolute-git-dir"], cwd=repo, text=True
                ).strip()
            )
            / f"rtm-audit-{v}.started"
        )
        with marker.open("x") as stream:
            stream.write(head + " " + key + "\n")
        observed = {}
        with fresh.active(v):
            for run in (795, 796):
                provider.select_fixture(run)
                observed[str(run)] = provider.outcomes_for(
                    item["data"]["groups"][str(run)], key
                )
        arc = {"run": v, "seal": key, "publication": head, "outcomes": observed}
        b.fresh.write(path, arc)
        decode(v, item, arc, key)
        print(v, seal.sha(path), flush=True)


def report():
    items, models, key = seal.load()
    outcomes = []
    records = {}
    for item in items:
        v = item["version"]
        path = seal.target(v)
        arc = b.fresh.read(path)
        outcomes.append(decode(v, item, arc, key))
        records[str(v)] = {"publication": arc["publication"], "sha256": seal.sha(path)}
    counts = score.previous.draws()
    panels = {}
    for name, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        y, phase = [np.stack(block) for block in zip(*outcomes[sl], strict=True)]
        extra = {
            m: {
                name: np.asarray(values)[sl]
                for name, values in rec["predictions"].items()
            }
            for m, rec in models.items()
        }
        panels[name] = score.evaluate(items[sl], y, phase, extra, counts)

    def passed(m):
        return all(p["tests"][m]["pass"] for p in panels.values())

    checks = {
        m: {k: v for k, v in rec.items() if k != "predictions"}
        for m, rec in models.items()
    }
    adopted = {m: checks[m]["valid"] and passed(m) for m in seal.MODELS}
    return {
        "commitment": key,
        "targets": 16384,
        "outcomes": records,
        "panels": panels,
        "models": checks,
        "directPass": passed("both"),
        "internalPass": adopted,
        "pass": all(adopted.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire")
    args = parser.parse_args()
    if args.acquire:
        acquire(args.acquire)
    else:
        print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
