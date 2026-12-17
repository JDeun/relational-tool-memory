"""R1744. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_trust_cause_stop_commitment as seal
import torch

panel, study = seal.panel, seal.reader.fit.study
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
                    if v >= 1739:
                        assert (
                            2 <= start <= 7 or 38 <= start <= 43
                        ) and 5 <= end - start <= 15
                    else:
                        assert 4 <= start <= 36 and 8 <= end - start <= 20
                    kind = 2 if provider.faulty_channel(split, g) else 1
                    phase[start:end] = kind
                    phase[end:] = kind + 2
                phases.append(phase)
    assert ids == panel.prev.panel.attempts(item) and np.shape(labels) == (32, 64)
    return np.asarray(labels), np.array(phases)


def acquire(items, key):
    head = panel.prev.timing.panel.signed.published([seal.SEAL, *seal.paths()])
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
                base = git / f"rtm-stop-{v}-{run}"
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


def summarize(raw, choices, phase, valid, novel):
    counts = study.trial.grade.prev.previous.old.earlier.score.draws()
    result = {}
    for name, start in (("usual", 0), ("shifted", 128)):
        sl = slice(start, start + 128)
        good = valid[sl]
        assert (good.reshape(4, 2, 16).sum(-1) == 8).all()

        def take(a, sl=sl, good=good):
            return a[sl][good].reshape(4, 2, 8, 64)

        def test(delta, mask=None, take=take):
            d = take(delta)
            return study.compare(
                d, np.ones_like(d, bool) if mask is None else take(mask), counts
            )

        pred = raw["internal"]
        brier = {k: float(take(v).mean()) for k, v in raw.items()}
        vs = {k: test(v - pred) for k, v in raw.items() if k != "internal"}
        stable = np.broadcast_to(
            (np.arange(len(valid)) % 32 >= 16)[:, None], phase.shape
        )
        masks = {k: phase == i for i, k in enumerate(study.trial.grade.score.NAMES)}
        masks.update(
            stable=stable,
            dynamic=~stable,
            novel=np.broadcast_to(novel[:, None], phase.shape),
        )
        effects = {}
        for k in ("uniform", "value"):
            d = raw[k] - pred
            effects[k] = {
                "groups": {g: test(d, m) for g, m in masks.items()},
                "mismatch": float(d[sl][~good].mean()),
            }
        mass = seal.reader.early.MASS
        timing = {
            k: [float(((v[sl][good] == t) @ mass).mean()) for t in range(8)]
            for k, v in choices.items()
        }
        assert all(abs(sum(v) - 1) < 1e-12 for v in timing.values())
        actual = choices["internal"][sl][good]
        changed = {
            k: float(((actual != c[sl][good]) @ mass).mean())
            for k, c in choices.items()
        }
        control = effects["value"]
        win = all(
            study.trial.grade.score.better(s)
            for k, s in vs.items()
            if k not in ("oracle", "delayed")
        )
        safe = control["mismatch"] >= 0 and all(
            q["n"] > 0 and q["gain"] >= 0
            for k, q in control["groups"].items()
            if k != "unaffected"
        )
        result[name] = {
            "brier": brier,
            "vs": vs,
            "timing": timing,
            "effects": effects,
            "changed": changed,
            "earlier": timing["internal"][-1] < timing["value"][-1],
            "pass": bool(win and safe),
        }
    return result


def report(items, key, data, choices):
    records, decoded = {}, []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        arc = panel.b.fresh.read(path)
        decoded.append(decode(item, arc, key))
        records[str(v)] = {"publication": arc["publication"], "sha256": seal.sha(path)}
    assert len({r["publication"] for r in records.values()}) == 1
    y, phase = [a.reshape(256, 64) for a in map(np.stack, zip(*decoded, strict=True))]
    valid = np.array([e["matched"] for e in items], bool).reshape(-1)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(256, -1)[:, 0]
    raw = study.policies(data, y, choices)
    results = summarize(raw, choices, phase, valid, novel)
    return {
        "run": 1744,
        "seal": key,
        "source": records,
        "newTargets": 16384,
        "panels": results,
        "primary": "internal",
        "pass": all(v["pass"] for v in results.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire", metavar="COMMITMENT")
    parser.add_argument("--half", type=int, choices=(0, 1))
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = seal.load()
    if args.acquire:
        assert args.acquire == data[1]
        chosen = (
            data[0] if args.half is None else data[0][4 * args.half : 4 * args.half + 4]
        )
        acquire(chosen, data[1])
    else:
        assert args.half is None
        print(json.dumps(report(*data), sort_keys=True, indent=2, allow_nan=False))
