"""R3455–3456. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_seal as seal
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
                    if v >= 3441:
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
                base = git / f"rtm-trust-review-{v}-{run}"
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


NAMES = seal.NAMES
SCHEDULES = seal.SCHEDULES
joint = seal.joint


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


def gains(doc, y, t):
    one = doc["one"][t]
    target = y[:, None, :]
    sums = np.zeros((10, 256, 9, 64))
    for initial, updated in zip(
        doc["first"][:, :, t], doc["last"][:, :, t], strict=True
    ):
        pred = seal.forecasts(doc, t, initial, updated)
        sums += (one - target) ** 2 - (pred - target) ** 2
    return sums / 5


def score(doc, y, mask, seeds=seal.SEEDS):
    assert y.shape == (256, 64) and np.isin(y, (0, 1)).all()
    assert tuple(NAMES) == (
        "internal",
        "direct",
        "mixed",
        "mlp",
        "linearized",
        "relationOff",
        "hold",
        "reset",
        "full",
        "common20",
    )
    raw = [gains(doc, y, t) for t in range(2)]
    points = []
    samples = []
    labels = []
    rows = {}
    for j, env in enumerate(("usual", "shifted")):
        sl = slice(j * 128, (j + 1) * 128)
        columns = []
        for t, s in enumerate(SCHEDULES):
            tag = f"{env}/{s}"
            w = doc["prob"][t]
            benefit = np.einsum("mhrt,hr->mht", raw[t][:, sl], w[sl])
            for phase, keep in mask.items():
                active = keep[sl]
                assert active.any()
                mean = benefit[:, active].mean(-1)
                rows[tag + "/" + phase] = {
                    "count": int(active.sum()),
                    "mean": dict(zip(NAMES, mean.tolist(), strict=True)),
                }
            jack = np.concatenate(
                [
                    joint.group(
                        doc["error"][t, h : h + 32],
                        raw[t][:, h : h + 32].mean(-1),
                        w[h : h + 32],
                    )
                    for h in range(sl.start, sl.stop, 32)
                ],
                axis=1,
            )
            np.testing.assert_allclose(
                jack.mean(1), benefit.mean((1, 2)), rtol=0, atol=1e-15
            )
            columns.extend(jack[0] - jack[1:])
            labels.extend(tag + "/internal/" + name for name in NAMES[1:])
        x = np.stack(columns, axis=1)
        assert x.shape == (128, 18)
        count = np.random.default_rng(seeds[j]).multinomial(
            32, [1 / 32] * 32, (20000, 4)
        )
        points.extend(x.mean(0))
        samples.append(count.reshape(-1, 128) @ x / 128)
    point = np.asarray(points)
    draws = np.column_stack(samples)
    assert draws.shape == (20000, 36)
    critical, lower = joint.simultaneous.simultaneous(point, draws)
    tests = {
        k: {
            "mean": float(point[i]),
            "lower": None if lower is None else float(lower[i]),
        }
        for i, k in enumerate(labels)
    }
    safe = [
        r["mean"]["internal"] >= 0 for k, r in rows.items() if not k.endswith("/all")
    ]
    assert len(safe) == 20 and len(tests) == 36
    return {
        "pass": lower is not None and bool((lower > 0).all()) and all(safe),
        "critical": critical,
        "tests": tests,
        "protected": sum(safe),
        "rows": rows,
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
    return {
        "run": 3456,
        "requests": int(y.size),
        "publication": publications.pop(),
        "seal": key,
        "sources": sources,
        **score(doc, y, masks(y, phase, items)),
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
