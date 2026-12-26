"""R3085–3086. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_online_current_boundary_trial as previous
import rtm_carry_online_current_increment_seal as seal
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
                    if v >= 3071:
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
                base = git / f"rtm-increment-review-{v}-{run}"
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


frozen = seal.frozen
NAMES = frozen.NAMES
W = frozen.fit.train.W
TARGETS = ("all", "matchedReturn")
effect = previous.effect


def controls(name):
    return tuple(name + "-fast" if k == "linearized" else k for k in frozen.CONTROLS)


def evaluate(doc, s, y, phase, matched, novel, seed):
    assert y.shape == phase.shape == (128, 64)
    assert seal.DRAWS == previous.seal.DRAWS
    sample = previous.draws(seed)
    masks = {
        "all": np.ones_like(phase, bool),
        "matchedReturn": (phase == 3) & matched[:, None],
        "change": phase == 1,
        "fault": phase == 2,
        "returnedFault": phase == 4,
        "novel": np.broadcast_to(novel[:, None], phase.shape),
    }
    results, primary = {}, []
    for t, schedule in enumerate(frozen.SCHEDULES):
        p = doc["forecast"][t, :, s]
        risk = dict(
            zip(
                NAMES,
                np.einsum("ahpt,p->aht", (p - y[:, None, :]) ** 2, W),
                strict=True,
            )
        )
        rows = {}
        for name in frozen.CANDIDATES:
            gains = {}
            for other in controls(name):
                gains[other] = {}
                for key in TARGETS:
                    r, v = effect(risk[other] - risk[name], masks[key], sample)
                    gains[other][key] = r
                    primary.append((f"{schedule}/{name}/{other}/{key}", r["mean"], v))
            protection = {
                k: effect(risk["none"] - risk[name], masks[k], sample)[0]
                for k in seal.PROTECT
            }
            rows[name] = {"gains": gains, "protect": protection}
        results[schedule] = {
            "candidates": rows,
            "brier": {k: float(v.mean()) for k, v in risk.items()},
        }
    return results, primary


def decide(tests, rows):
    assert len(tests) == 160 and frozen.SCHEDULES == previous.frozen.SCHEDULES
    main = previous.family(tests, {name: controls(name) for name in frozen.CANDIDATES})
    result = {}
    for name in frozen.CANDIDATES:
        bound = [
            r["lower"]
            for label, r in main["contrasts"].items()
            if label.split("/")[2] == name
        ]
        lin = [
            r
            for label, r in main["contrasts"].items()
            if label.split("/")[2:4] == [name, name + "-fast"]
        ]
        assert len(lin) == 8
        protect = [
            s["candidates"][name]["protect"][k]["mean"]
            for env in rows.values()
            for s in env.values()
            for k in seal.PROTECT
        ]
        assert len(bound) == 40 and len(protect) == 20
        missing = main["critical"] is None or None in protect
        safe = None if None in protect else min(protect) >= 0
        result[name] = {
            "protected": safe,
            "linearMeanWins": sum(r["mean"] is not None and r["mean"] > 0 for r in lin),
            "linearAllLowerPositive": None
            if main["critical"] is None
            else all(r["lower"] > 0 for r in lin),
            "internalAdvantage": None if missing else min(bound) > 0 and safe,
        }
    return result, main


def report(items, key, doc):
    sources, ys, phases = {}, [], []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        arc = panel.b.fresh.read(path)
        y, phase = decode(item, arc, key)
        ys.append(y)
        phases.append(phase)
        sources[str(v)] = {"sha256": seal.sha(path), "publication": arc["publication"]}
    assert len({s["publication"] for s in sources.values()}) == 1
    y, phase = np.concatenate(ys), np.concatenate(phases)
    matched = np.array([e["matched"] for e in items], bool).reshape(256)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(256)
    assert y.shape == (256, 64) and np.isin(y, (0, 1)).all()
    rows = {}
    tests = []
    for j, k in enumerate(("usual", "shifted")):
        s = slice(128 * j, 128 * (j + 1))
        rows[k], effects = evaluate(
            doc, s, y[s], phase[s], matched[s], novel[s], seal.SEEDS[j]
        )
        tests.extend(effects)
    decision, primary = decide(tests, rows)
    return {
        "run": 3086,
        "seal": key,
        "sources": sources,
        "requests": 16384,
        "rows": rows,
        "decision": decision,
        "primary": primary,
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
