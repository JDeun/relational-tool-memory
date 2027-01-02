"""R3245–3246. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_online_current_second_seal as seal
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
                    if v >= 3231:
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
                base = git / f"rtm-second-review-{v}-{run}"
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


a = seal.a
gate = seal.frozen.gate
NAMES = seal.NAMES
SCHEDULES = seal.SCHEDULES


def masks(y, phase, items):
    matched = np.array([e["matched"] for e in items], bool).reshape(256, 1)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(256, 1)
    return {
        "all": np.ones_like(y, bool),
        "matchedReturn": matched & (phase == 3),
        "change": phase == 1,
        "fault": phase == 2,
        "returnedFault": phase == 4,
        "novel": np.broadcast_to(novel, y.shape),
    }


def score(z, diff, mask):
    rows = {}
    samples = []
    points = []
    names = []
    parts = {}
    assert z.shape == (10, 2, 256, 9) and diff.shape == (2, 256, 9, 64)
    for i, env in enumerate(gate.prior.ENVS):
        effects = []
        sl = slice(128 * i, 128 * (i + 1))
        for t, s in enumerate(SCHEDULES):
            tag = f"{env}/{s}"
            subgroup = []
            rates = []
            for j in range(sl.start, sl.stop, 32):
                x = z[:, t, j : j + 32]
                w, rate = seal.frozen.bounded.decisions(x)
                subgroup.append(a.integrate(x, diff[t, j : j + 32], w))
                rates.append(rate)
            g = np.concatenate([r[0] for r in subgroup], axis=1)
            jack = np.concatenate([r[1] for r in subgroup], axis=1)
            np.testing.assert_allclose(
                g.mean((1, 2)), jack.mean(-1), atol=1e-15, rtol=0
            )
            parts[tag] = {
                "readRate": float(np.mean(rates)),
                "switch": np.mean([r[2] for r in subgroup], axis=0).tolist(),
            }
            for k, m in mask.items():
                active = m[sl]
                assert active.any()
                values = g[:, active].mean(-1)
                rows[tag + "/" + k] = {
                    "count": int(active.sum()),
                    "mean": dict(zip(NAMES, values.tolist(), strict=True)),
                }
            for k, name in enumerate(NAMES):
                if k == a.TARGET:
                    continue
                effects.append(jack[a.TARGET] - jack[k])
                names.append(tag + "/internal/" + name)
        values = np.stack(effects, -1)
        rng = np.random.default_rng(seal.SEEDS[i])
        weights = rng.multinomial(32, np.full(32, 1 / 32), (20000, 4)).reshape(
            20000, 128
        )
        points.append(values.mean(0))
        samples.append((weights @ values) / 128)
    mu = np.concatenate(points)
    critical, lower = gate.prior.rep.panel.trial.previous.simultaneous.simultaneous(
        mu, np.column_stack(samples)
    )
    assert len(rows) == 24 and len(mu) == len(names) == 36
    tests = {
        k: {"mean": float(mu[i]), "lower": None if lower is None else float(lower[i])}
        for i, k in enumerate(names)
    }
    safe = [
        r["mean"]["internal"] >= 0
        for tag, r in rows.items()
        if not tag.endswith("/all")
    ]
    assert len(safe) == 20
    passed = lower is not None and bool((lower > 0).all()) and all(safe)
    return {
        "pass": passed,
        "tests": tests,
        "critical": critical,
        "protected": sum(safe),
        "rows": rows,
        "parts": parts,
        "names": NAMES,
    }


def report(items, key, doc):
    labels = []
    sources = {}
    publications = set()
    for item in items:
        v = item["version"]
        path = seal.target(v)
        arc = panel.b.fresh.read(path)
        publications.add(arc["publication"])
        labels.append(decode(item, arc, key))
        sources[v] = seal.sha(path)
    assert len(publications) == 1
    y, phase = [np.concatenate(x) for x in zip(*labels, strict=True)]
    assert y.shape == (256, 64) and np.isin(y, (0, 1)).all()
    diff = (doc["one"] - y[:, None, :]) ** 2 - (
        doc["pairs"][:, :, :, 5] - y[:, None, :]
    ) ** 2
    return {
        "run": 3246,
        "requests": int(y.size),
        "publication": publications.pop(),
        "seal": key,
        "sources": sources,
        **score(doc["scores"], diff, masks(y, phase, items)),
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
