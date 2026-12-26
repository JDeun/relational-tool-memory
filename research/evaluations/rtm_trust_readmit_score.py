"""R1346. Separate linkage correctness and realized post-resumption utility."""

import json

import numpy as np
import rtm_trust_readmit as run
import torch

old, b = run.old, run.b
trial = old.trial
LOCK = "e01e5e16cac05234fca8b2bbf353439ce81e0cc7c9d084bc8ebdcb0714c6127e"


def first(row):
    return next((end for _, end in row if end is not None), None)


def details(modes, matched, phase, costs, offset):
    rows = []
    idx = slice(offset, offset + 128)
    events = {k: [first(a) for a in v["events"][idx]] for k, v in modes.items()}
    for i, t in enumerate(events["immediate"]):
        if t is None:
            assert all(a[i] is None for a in events.values())
            continue
        j, g = divmod(i, 32)

        def window(size, j=j, g=g, t=t):
            def gain(left, right):
                return float((costs[left] - costs[right])[j, g, t : t + size].mean())

            return {
                "n": min(64 - t, size),
                "use": gain("ignore", "force"),
                "delay": gain("immediate", run.PRIMARY),
            }

        rows.append(
            {
                "cohort": 1324 + (offset // 32) + j,
                "groupIndex": g,
                "matched": bool(matched[j, g]),
                "phase": int(phase[j, g, t]),
                "index": {k: a[i] for k, a in events.items()},
                "eight": window(8),
                "toEnd": window(64),
            }
        )
    stats = {
        k: {
            label: sum(
                row["matched"] == flag and row["index"][k] is not None for row in rows
            )
            for label, flag in (("matched", True), ("wrong", False))
        }
        for k in modes
    }
    return rows, stats


def report():
    data = b.fresh.read(run.PATH)
    assert run.study.digest(data) == LOCK and data == run.prepare()
    items, _, _, key = trial.load()
    root = trial.trial.root
    ref = json.loads((root / "rtm-autoresearch-1324-trial.json").read_bytes())
    earlier = json.loads((root / "rtm-autoresearch-1344-blind.json").read_bytes())
    assert (
        earlier["predictions"] == run.LOCK
        and key == ref["commitment"] == run.study.diag.KEY
    )
    head = trial.verify.publication([trial.SEAL, *trial.files()], ref["publication"])
    outcomes = []
    for item in items:
        v = item["version"]
        path = trial.target(v)
        assert trial.sha(path) == ref["targets"][str(v)]
        arc = b.fresh.read(path)
        assert arc["publication"] == head
        outcomes.append(trial.decode(v, item, arc, key))
    y, phase = map(np.stack, zip(*outcomes, strict=True))
    flags = np.array([e["matched"] for e in items], bool)
    base = b.fresh.read(run.study.PATH)["predictions"]
    modes = data["modes"]
    assert not modes.keys() & base.keys()
    pred = base | {k: v["predictions"] for k, v in modes.items()}
    counts = old.draws()
    panels = {}
    for name, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        matched = flags[sl]
        order = old.indices(matched)
        costs = {k: (np.asarray(v)[sl] - y[sl]) ** 2 for k, v in pred.items()}
        means = {k: float(v.mean()) for k, v in costs.items()}
        assert all(means[k] == earlier["panels"][name]["brier"][k] for k in base)
        rows, stats = details(modes, matched, phase[sl], costs, 32 * start)
        ref = stats["immediate"]
        assert all(
            ref[k] == v["trust"]["resumed"]
            for k, v in earlier["panels"][name]["details"].items()
        )
        mine = stats[run.PRIMARY]
        guard = mine["wrong"] < ref["wrong"] and mine["matched"] >= ref["matched"]
        excess = {
            "matched": float((costs[run.PRIMARY] - costs["force"])[matched].mean()),
            "wrong": float((costs[run.PRIMARY] - costs["ignore"])[~matched].mean()),
        }
        vs = {
            k: old.compare(x - costs[run.PRIMARY], order, counts)
            for k, x in costs.items()
            if k != run.PRIMARY
        }
        panels[name] = {
            "firstResumptions": rows,
            "counts": stats,
            "guard": guard,
            "brier": means,
            "excess": excess,
            "vs": vs,
            "pass": guard
            and max(excess.values()) <= 0.0005
            and all(
                x["gain"] >= 0.0005 and min(x["families"]) > 0 and x["bounds"][0] > 0
                for x in vs.values()
            ),
        }
    assert sum(len(v["firstResumptions"]) for v in panels.values()) == 14
    return {
        "run": 1346,
        "source": LOCK,
        "newTargets": 0,
        "eligible": False,
        "panels": panels,
        "primary": run.PRIMARY,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
