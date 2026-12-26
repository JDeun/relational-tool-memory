"""R1929. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_delivery_commitment as seal
import torch

panel, trial = seal.panel, seal.trial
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
                    if v >= 1921:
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
    head = panel.previous.prev.timing.panel.signed.published([seal.SEAL, *seal.paths()])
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
                base = git / f"rtm-delivery-{v}-{run}"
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


def losses(doc, base, y):
    q = trial.scenarios()
    values = np.empty((len(q), len(seal.NAMES), 256, 64))
    rates = np.empty((len(q), len(seal.RULES), 256))
    assert y.shape == (256, 64) and np.isin(y, [0, 1]).all()
    for j, outcome in enumerate(y):
        out, prior, _, flag = seal.review.actions(doc, base, j)
        loss = (out - outcome) ** 2
        data = np.concatenate(
            [loss, loss[3:7].mean(0, keepdims=True), (prior - outcome) ** 2]
        )
        values[:, :, j] = np.einsum("ci,ait->cat", q, data, optimize=True)
        rates[:, :, j] = q @ flag.T
    for a in (values, rates):
        np.testing.assert_allclose(
            a[-1], 0.5 * a[0] + 0.25 * (a[4] + a[5]), atol=1e-12, rtol=0
        )
    assert not rates[0].any() and (rates[3] == 1).all()
    return values, rates


def draws(seed):
    rng = np.random.default_rng(seed)
    return (
        rng.multinomial(32, np.full(32, 1 / 32), size=(50000, 4))
        .reshape(50000, 128)
        .astype(float)
    )


def effect(d, m, w):
    assert d.shape == m.shape and len(d) == 128
    count = m.sum(-1)
    if not count.sum():
        return {"n": 0, "mean": None, "bounds": None}
    sums = (d * m).sum(-1)
    den = w @ count
    samples = (w @ sums)[den > 0] / den[den > 0]
    return {
        "n": int(count.sum()),
        "mean": float(sums.sum() / count.sum()),
        "bounds": np.quantile(samples, [0.025, 0.975]).tolist(),
        "valid": len(samples),
    }


def grade(risk, rates, steps, phase, matched, novel, seed):
    w = draws(seed)
    t = np.arange(64)
    current = t == steps[:, 3:4]
    reviewed = t >= steps[:, 3:4]
    protect = {
        k: reviewed & matched[:, None] & (phase == i)
        for i, k in enumerate(trial.PROTECT[:4], 1)
    }
    protect["unmatched"] = reviewed & ~matched[:, None]
    protect["novel"] = reviewed & novel[:, None]
    i = seal.PRIMARY
    ref = seal.NAMES.index("mixture")
    cases = {}
    for name, a, r in zip(trial.CASES, risk, rates, strict=True):
        cases[name] = {
            "reviewedBrier": dict(
                zip(seal.NAMES, a[:, reviewed].mean(1).tolist(), strict=True)
            ),
            "selectedError": dict(zip(seal.RULES, r.mean(1).tolist(), strict=True)),
            "gain": {
                k: effect(a[j] - a[i], reviewed, w)
                for j, k in enumerate(seal.NAMES)
                if j != i
            },
        }
    main = cases["mixture"]["gain"]
    a, r = risk[-1], rates[-1]
    safe = {k: effect(a[ref] - a[i], m, w) for k, m in protect.items()}
    secondary = {
        "likelyDetectionGain": effect(
            (r[1] - r[0])[:, None], np.ones((128, 1), bool), w
        ),
        "impactImmediateGain": effect(a[1] - a[0], current, w),
        "impactReviewedGain": effect(a[1] - a[0], reviewed, w),
        "impactFutureGain": effect(a[1] - a[0], reviewed & ~current, w),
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
        "replicated": all(
            secondary[k]["bounds"][0] > 0
            for k in ("likelyDetectionGain", "impactImmediateGain")
        ),
    }


def report(items, key, doc, base):
    records, ys, phases = {}, [], []
    for item in items:
        v = item["version"]
        arc = panel.b.fresh.read(seal.target(v))
        y, phase = decode(item, arc, key)
        ys.append(y)
        phases.append(phase)
        records[str(v)] = {
            "sha256": seal.sha(seal.target(v)),
            "publication": arc["publication"],
        }
    assert len({a["publication"] for a in records.values()}) == 1
    risk, rates = losses(doc, base, np.concatenate(ys))
    matched = np.array([item["matched"] for item in items], bool).reshape(256)
    novel = np.array([item["data"]["novel"] for item in items], bool).reshape(256)
    result = {}
    for j, k in enumerate(("usual", "shifted")):
        sl = slice(128 * j, 128 * (j + 1))
        result[k] = grade(
            risk[:, :, sl],
            rates[:, :, sl],
            base["steps"][sl],
            np.concatenate(phases)[sl],
            matched[sl],
            novel[sl],
            192901 + j,
        )
    gains = [r["cases"]["mixture"]["gain"] for r in result.values()]
    return {
        "run": 1929,
        "seal": key,
        "sources": records,
        "targets": 16384,
        "histories": 256,
        "panels": result,
        "predictionMet": all(x["mixture"]["mean"] > 0 for x in gains)
        and min(x["impact"]["mean"] for x in gains) <= 0.0005,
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
