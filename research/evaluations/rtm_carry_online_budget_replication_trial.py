"""R3661–3664. Verify the remote publication, collect signed targets and score."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_replication_seal as seal
import rtm_carry_online_budget_trial as prior
import torch

panel = seal.panels
fresh = seal.domains
provider = fresh.provider
repo = seal.REPO
NAMES = seal.NAMES
joint = seal.old.joint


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
            decode(item, panel.b.fresh.read(path), key)
            continue
        records = {}
        with fresh.active(v):
            for run in (795, 796):
                provider.select_fixture(run)
                base = git / f"rtm-replication-review-{v}-{run}"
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


def panel_scores(doc, y, masks):
    shared = seal.common(doc)
    rows = {}
    columns = [[], []]
    assert y.shape == (256, 64) and np.isin(y, (0, 1)).all()
    for t, schedule in enumerate(seal.SCHEDULES):
        before = (doc["one"][t] - y[:, None]) ** 2
        gains = np.zeros((12, 256, 9, 64))
        for seed in range(5):
            preds = seal.forecasts(doc, t, seed, shared)
            gains += before - (preds - y[:, None]) ** 2
        gains /= 5
        assert not gains[-1].any()
        w = doc["prob"][t]
        for j, env in enumerate(("usual", "shifted")):
            sl = slice(j * 128, (j + 1) * 128)
            tag = f"{env}/{schedule}"
            score = (gains[:, sl] * w[sl, :, None]).sum(2)
            for name, mask in masks.items():
                valid = mask[sl]
                assert valid.any()
                mean = score[:, valid].mean(1)
                rows[tag + "/" + name] = {
                    "count": int(valid.sum()),
                    "mean": dict(zip(NAMES, mean.tolist(), strict=True)),
                }
            blocks = []
            for h in range(sl.start, sl.stop, 32):
                part = slice(h, h + 32)
                block = joint.group(
                    doc["error"][t, part], gains[:, part].mean(-1), w[part]
                )
                blocks.append(block)
            x = np.column_stack(blocks)
            np.testing.assert_allclose(
                x.mean(1), score.mean((1, 2)), atol=1e-15, rtol=0
            )
            columns[j].append((x[0] - x[1:]).T)
    return rows, np.stack([np.column_stack(c) for c in columns])


def aggregate(evaluations):
    assert len(evaluations) == 4
    panels, series = zip(*evaluations, strict=True)
    values = np.stack(series)
    assert values.shape == (4, 2, 128, 22)
    points = []
    samples = []
    labels = []
    for j, env in enumerate(("usual", "shifted")):
        x = values[:, j].reshape(512, 22)
        counts = np.random.default_rng(seal.SEEDS[j]).multinomial(
            32, [1 / 32] * 32, (20000, 16)
        )
        samples.append(counts.reshape(20000, 512) @ x / 512)
        points.extend(x.mean(0))
        labels.extend(f"{env}/{s}/{name}" for s in seal.SCHEDULES for name in NAMES[1:])
    draws = np.column_stack(samples)
    mu = np.array(points)
    assert draws.shape == (20000, 44) and len(set(labels)) == 44
    critical, low = joint.simultaneous.simultaneous(mu, draws)
    tests = {}
    se = draws.std(0, ddof=1)
    for i, label in enumerate(labels):
        tag, name = label.rsplit("/", 1)
        reference = [p[tag + "/all"]["mean"] for p in panels]
        avg = np.mean([r["internal"] - r[name] for r in reference])
        assert abs(avg - mu[i]) < 1e-15
        tests[label] = {
            "mean": float(mu[i]),
            "se": float(se[i]),
            "lower": None if low is None else float(low[i]),
        }
    rows = {
        key: {
            name: float(np.mean([p[key]["mean"][name] for p in panels]))
            for name in NAMES
        }
        for key in panels[0]
    }
    guard = [v["internal"] >= 0 for k, v in rows.items() if not k.endswith("/all")]
    assert len(rows) == 24 and len(guard) == 20
    positive = None if low is None else int((low > 0).sum())
    return {
        "pass": positive == 44 and all(guard),
        "critical": critical,
        "positive": positive,
        "tests": tests,
        "protected": sum(guard),
        "rows": rows,
        "panels": panels,
        "names": NAMES,
    }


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
    results = [panel_scores(d, *p) for d, p in zip(docs, panels, strict=True)]
    return {
        "run": 3664,
        "requests": 65536,
        "histories": 1024,
        "publication": head,
        "seal": key,
        "sources": sources,
        "seeds": seal.SEEDS,
        "draws": 20000,
        **aggregate(results),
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
