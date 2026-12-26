"""R2077. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_transfer_decompose as analysis
import rtm_carry_transfer_expire_trial as study
import rtm_carry_transfer_prospective_seal as seal
import torch

panel = seal.panel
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
                    if v >= 2067:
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
            decode(item, panel.b.fresh.read(path), key)
            continue
        records = {}
        with fresh.active(v):
            for run in (795, 796):
                provider.select_fixture(run)
                base = git / f"rtm-size-transfer-{v}-{run}"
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


def decide(usual, shifted, contrast):
    enough = min(usual["histories"], shifted["histories"]) >= 64
    if not enough:
        return "insufficient"
    if usual["bounds"][0][1] < 0 and contrast["bounds"][0][1] < 0:
        return "replicated"
    return "not_replicated"


def paired(pred, y, table, draws, j):
    part = table[table[:, 0] // 128 == j]
    h, t, _, _, i, k, _, first = part.T
    n = len(np.unique(h))
    out = {
        "histories": n,
        "pairs": len(h),
        "requests": len(np.unique(part[:, :2], axis=0)),
    }
    if n < 64:
        return out, None
    np.testing.assert_allclose(
        pred[:, h, i, first], pred[:, h, k, first], rtol=0, atol=1e-10
    )
    delta = analysis.terms(pred[:, h, i, t], pred[:, h, k, t], y[h, t])
    value, dist = analysis.summarize(h % 128, delta, draws)
    ref = analysis.test.contrast(pred, y, part, draws, 128 * j)
    np.testing.assert_allclose(
        value["average"][0], ref["difference"]["mean"], rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(
        value["bounds"][0], ref["difference"]["bounds"], rtol=0, atol=1e-14
    )
    return {
        **out,
        **value,
        "delivered": ref["delivered"],
        "flipped": ref["flipped"],
    }, dist


def report(items, key, p, groups):
    sources, ys, phases = {}, [], []
    for item in items:
        v = item["version"]
        arc = panel.b.fresh.read(seal.target(v))
        y, phase = decode(item, arc, key)
        ys.append(y)
        phases.append(phase)
        sources[str(v)] = {
            "sha256": seal.sha(seal.target(v)),
            "publication": arc["publication"],
        }
    assert len({r["publication"] for r in sources.values()}) == 1
    matched = np.array([item["matched"] for item in items], bool).reshape(256)
    novel = np.array([item["data"]["novel"] for item in items], bool).reshape(256)
    y, phase = np.concatenate(ys), np.concatenate(phases)
    rows = {}
    assert tuple(p["names"]) == study.NAMES and study.NAMES[1:3] == ("always", "erase")
    assert tuple(p["sizes"]) == ("small", "large")
    for size, pred in zip(p["sizes"].tolist(), p["forecast"], strict=True):
        parts = {}
        policy = {}
        samples = []
        for j, k in enumerate(("usual", "shifted")):
            s = slice(128 * j, 128 * (j + 1))
            draws = study.previous.old.draws(seal.SEEDS[j])
            parts[k], boot = paired(pred[1:3], y, p["pairs"], draws, j)
            samples.append(boot)
            policy[k] = study.evaluate(
                pred[:, s],
                y[s],
                phase[s],
                matched[s],
                novel[s],
                {name: mask[s] for name, mask in groups.items()},
                seal.SEEDS[j],
            )
        contrast = None
        if all(v is not None for v in samples):
            contrast = {
                "average": (
                    np.array(parts["usual"]["average"]) - parts["shifted"]["average"]
                ).tolist(),
                "bounds": np.quantile(
                    samples[0] - samples[1], [0.025, 0.975], axis=0
                ).T.tolist(),
            }
        status = decide(parts["usual"], parts["shifted"], contrast)
        rows[size] = {
            "paired": parts,
            "contrast": contrast,
            "status": status,
            "policy": policy,
            "policyPass": all(v["pass"] for v in policy.values()),
        }
    main = rows["large"]
    return {
        "run": 2077,
        "sources": sources,
        "seal": key,
        "targets": 16384,
        "histories": 256,
        "columns": ["difference", "change", "midpoint"],
        "rows": rows,
        "primary": main["status"],
        "pass": main["policyPass"],
        "predictionMet": main["status"] == "replicated" and not main["policyPass"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = seal.load()
    if args.acquire:
        assert args.acquire == data[1]
        acquire(data[0], data[1])
    else:
        print(json.dumps(report(*data), sort_keys=True, indent=2, allow_nan=False))
