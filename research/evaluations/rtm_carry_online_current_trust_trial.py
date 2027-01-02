"""R2464–2465. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_online_current_trust_allocation as strat
import rtm_carry_online_current_trust_seal as seal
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
                    if v >= 2449:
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


def draws(seed):
    rng = np.random.default_rng(seed)
    return (
        rng.multinomial(32, np.full(32, 1 / 32), size=(seal.DRAWS, 4))
        .reshape(seal.DRAWS, 128)
        .astype(float)
    )


frozen = seal.frozen
NAMES = frozen.NAMES
W = frozen.study.test.W
TARGETS = ("all", "matchedReturn")


def ablation(name):
    if name == "paired_internal":
        return "limited", 0.01
    if name == "cal_internal":
        return "conditional", 0.05
    return "half", 0.05


def pass_all(rows, protect, assignment, changed):
    if (
        any(v["mean"] is None for v in protect.values())
        or any(not r[k]["n"] for r in rows.values() for k in TARGETS)
        or not assignment["n"]
    ):
        return None
    return bool(
        changed >= 0.01
        and min(v["mean"] for v in protect.values()) >= 0
        and assignment["bounds"][0] > 0
        and min(r[k]["bounds"][0] for r in rows.values() for k in TARGETS) > 0
    )


def above(row):
    return row["bounds"][0] > 0 if row["n"] else None


def both(seq):
    values = list(seq)
    return None if None in values else all(values)


def contrast(sample, mask):
    # Cache denominators while retaining R2397 history weights and valid draws.
    count = mask.sum(-1)
    n = int(count.sum())
    den = sample @ count
    valid = den > 0

    def effect(delta):
        if not n:
            return {"n": 0, "mean": None, "bounds": None}
        sums = (delta * mask).sum(-1)
        vals = (sample @ sums)[valid] / den[valid]
        return {
            "n": n,
            "valid": len(vals),
            "mean": float(sums.sum() / n),
            "bounds": np.quantile(vals, [0.025, 0.975]).tolist(),
        }

    return effect


def evaluate(doc, s, y, phase, matched, novel, seed):
    assert y.shape == phase.shape == (128, 64)
    sample = draws(seed)
    masks = {
        "all": np.ones_like(y, bool),
        "change": phase == 1,
        "fault": phase == 2,
        "matchedReturn": (phase == 3) & matched[:, None],
        "returnedFault": phase == 4,
        "novel": np.broadcast_to(novel[:, None], y.shape),
    }
    effects = {k: contrast(sample, v) for k, v in masks.items()}

    def compare(d):
        return {k: effects[k](d) for k in TARGETS}

    result = {}
    for t, schedule in enumerate(frozen.SCHEDULES):
        p = doc["forecast"][t, :, s]
        assert p.shape == (len(NAMES), 128, 9, 64)
        alpha = dict(zip(NAMES, doc["alpha"][t, :, s], strict=True))
        stop, error = doc["stop"][t, s], doc["wrong"][t, s]
        risk = np.einsum("ahpt,p->aht", (p - y[:, None, :]) ** 2, W)
        scores = dict(zip(NAMES, risk, strict=True))
        base, full = (p[NAMES.index(k)] for k in ("none", "full"))
        rows = {}
        for name in frozen.CANDIDATES:
            a = alpha[name]
            ab, threshold = ablation(name)
            changed = float(((abs(a - alpha[ab]) >= threshold) @ W).mean())
            peers = {
                k: compare(v - scores[name]) for k, v in scores.items() if k != name
            }
            protect = {
                k: effects[k](scores["none"] - scores[name]) for k in seal.PROTECT
            }
            actual, avg, random, cost = strat.losses(
                base, full, y[:, None, :], a, stop, error
            )
            np.testing.assert_allclose(
                np.einsum("hpt,p->ht", actual, W), scores[name], rtol=0, atol=1e-13
            )
            np.testing.assert_allclose(random - cost, avg, rtol=0, atol=1e-13)
            assignment = compare(np.einsum("hpt,p->ht", avg - actual, W))
            fast = {
                "internal": "linearized",
                "cal_internal": "cal_linearized",
                "paired_internal": "paired_linearized",
            }.get(name, name + "-fast")
            rows[name] = {
                "specific": pass_all(peers, protect, assignment["all"], changed),
                "ablation": ab,
                "changed": changed,
                "threshold": threshold,
                "assignment": assignment,
                "protect": protect,
                "gains": peers,
                "linearized": fast,
            }
        result[schedule] = {
            "candidates": rows,
            "brier": {k: float(v.mean()) for k, v in scores.items()},
            "meanWeight": {k: float((v @ W).mean()) for k, v in alpha.items()},
            "wrong": float((error @ W).mean()),
        }
    return result


def decide(rows):
    def candidate(env, schedule, name):
        return env[schedule]["candidates"][name]

    return {
        "gemma": both(
            above(
                candidate(env, "alarm", "gemma-e2b")["gains"]["gemma-e2b-fast"]["all"]
            )
            for env in rows.values()
        ),
        "calibration": both(
            above(candidate(env, s, "cal_internal")["gains"]["internal"]["all"])
            for env in rows.values()
            for s in frozen.SCHEDULES
        ),
        "specific": {
            s: {
                k: both(candidate(env, s, k)["specific"] for env in rows.values())
                for k in frozen.CANDIDATES
            }
            for s in frozen.SCHEDULES
        },
    }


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
    for j, k in enumerate(("usual", "shifted")):
        s = slice(128 * j, 128 * (j + 1))
        rows[k] = evaluate(doc, s, y[s], phase[s], matched[s], novel[s], seal.SEEDS[j])
    return {
        "run": 2465,
        "seal": key,
        "sources": sources,
        "requests": 16384,
        "rows": rows,
        "decision": decide(rows),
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
