"""R1953. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_delivery_timing_commitment as seal
import rtm_carry_delivery_transfer as old
import torch

panel, trial = seal.panel, seal.source.study.trial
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
                    if v >= 1946:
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
                base = git / f"rtm-timing-{v}-{run}"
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


def losses(doc, decisions, y):
    assert y.shape == (256, 64) and np.isin(y, [0, 1]).all()
    base, p = seal.source.replay(doc)
    q = trial.scenarios()
    values = np.empty((len(q), 27, 256, 64))
    timings = np.zeros((2, 25, 8))
    for j, outcome in enumerate(y):
        pred = seal.frozen.forecast(base, p, j, decisions)
        values[:, :, j] = np.einsum(
            "ci,ait->cat", q, (pred - outcome) ** 2, optimize=True
        )
        freq = q[-1, base["original"][j] ^ seal.source.run.IDS]
        timings[j // 128] += (
            np.einsum("i,aik->ak", freq, np.eye(8)[decisions[j, 0]], optimize=True)
            / 128
        )
    np.testing.assert_allclose(
        values[-1], 0.5 * values[0] + 0.25 * (values[4] + values[5]), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(timings.sum(-1), 1, rtol=0, atol=1e-12)
    return values, timings


def grade(risk, histogram, phase, matched, novel, seed):
    weights = old.draws(seed)
    assert risk.shape == (8, 27, 128, 64)
    full = np.ones_like(phase, bool)
    protect = {
        k: matched[:, None] & (phase == j) for j, k in enumerate(trial.PROTECT[:4], 1)
    }
    protect.update(unmatched=full & ~matched[:, None], novel=full & novel[:, None])
    names = seal.NAMES
    assert names[0] == "advantage_internal"
    cases = {}
    for name, a in zip(trial.CASES, risk, strict=True):
        cases[name] = {
            "brier": dict(zip(names, a.mean((1, 2)).tolist(), strict=True)),
            "gain": {
                k: old.effect(a[i] - a[0], full, weights)
                for i, k in enumerate(names)
                if i
            },
        }
    main = cases["mixture"]["gain"]
    risk = risk[-1]
    safe = {
        k: old.effect(risk[names.index("mixture")] - risk[0], mask, weights)
        for k, mask in protect.items()
    }
    ref = risk[names.index("adaptive")]
    secondary = {
        k: old.effect(risk[names.index(k)] - ref, full, weights)
        for k in ("newest", "advantage_internal", *(f"fixed{j}" for j in range(1, 9)))
    }
    gates = {
        "margin": all(v["mean"] >= 0.0005 for v in main.values()),
        "paired": all(v["bounds"][0] > 0 for v in main.values()),
        "protected": all(v["n"] > 0 and v["mean"] >= 0 for v in safe.values()),
        "original": cases["original"]["gain"]["mixture"]["mean"] >= -0.0005,
    }
    return {
        "cases": cases,
        "protected": safe,
        "secondary": secondary,
        "gates": gates,
        "pass": all(gates.values()),
        "replicated": secondary["fixed4"]["bounds"][0] > 0,
        "timing": dict(zip(names[:-2], histogram.tolist(), strict=True)),
    }


def report(items, key, doc, decisions):
    records, ys, phases = {}, [], []
    for item in items:
        v = item["version"]
        archive = panel.b.fresh.read(seal.target(v))
        y, phase = decode(item, archive, key)
        ys.append(y)
        phases.append(phase)
        records[str(v)] = {
            "sha256": seal.sha(seal.target(v)),
            "publication": archive["publication"],
        }
    assert len({a["publication"] for a in records.values()}) == 1
    risk, timing = losses(doc, decisions, np.concatenate(ys))
    matched = np.array([item["matched"] for item in items], bool).reshape(256)
    novel = np.array([item["data"]["novel"] for item in items], bool).reshape(256)
    result = {}
    for j, k in enumerate(("usual", "shifted")):
        sl = slice(128 * j, 128 * (j + 1))
        result[k] = grade(
            risk[:, :, sl],
            timing[j],
            np.concatenate(phases)[sl],
            matched[sl],
            novel[sl],
            195301 + j,
        )
    gains = [r["cases"]["mixture"]["gain"] for r in result.values()]
    return {
        "run": 1953,
        "seal": key,
        "sources": records,
        "targets": 16384,
        "histories": 256,
        "panels": result,
        "predictionMet": all(x["mixture"]["mean"] > 0 for x in gains)
        and min(x["adaptive"]["mean"] for x in gains) < 0.0005,
        "secondaryReplicated": all(r["replicated"] for r in result.values()),
        "pass": all(r["pass"] for r in result.values()),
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
