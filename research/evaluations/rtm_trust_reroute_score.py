"""R1309. Separate the marginal effects of a new observation and a new budget."""

import argparse
import json

import numpy as np
import rtm_trust_reroute as study
import rtm_trust_reserve_score as prev
import torch

b, plan, old = study.b, study.plan, prev.old
primary = "conflict_both"


def report(key):
    doc = b.fresh.read(study.PATH)
    base = b.fresh.read(study.reserve.PATH)
    assert (
        study.digest(doc) == key and study.digest(base) == doc["source"] == study.LOCK
    )
    earlier = json.loads(
        (study.reserve.win.root / "rtm-autoresearch-1307-reserve.json").read_bytes()
    )
    assert earlier["source"] == study.LOCK
    _, y, phase = plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    active = np.isin(phase, [1, 2])

    def measure(z):
        return old.measures(np.asarray(z), y, phase)

    costs = {}
    for path, lock, names in (
        (plan.PATH, base["source"], plan.policy.POLICIES),
        (prev.extra.PATH, prev.EXTRA, prev.extra.NAMES),
    ):
        checks = b.fresh.read(path)
        assert study.digest(checks) == lock
        for name in names:
            if name != "all":
                costs[name] = measure([r[name]["joint"] for r in checks["paths"]])
    rows = base["entries"]
    for name in rows[0]["pick"]:
        indices = [r["pick"][name] for r in rows]
        for j, mode in enumerate(("persist", "current", "until", "differentRoutine")):
            if j and name != "conflict":
                continue
            z = [
                np.where(
                    np.asarray(r["masks"][j][i])[:, None, None],
                    r["post"][i],
                    r["prior"],
                )
                for i, r in zip(indices, rows, strict=True)
            ]
            costs[name + "_" + mode] = measure(z)
    costs["uniform_persist"] = tuple(
        x.mean(1)
        for x in old.measures(
            np.array([r["post"] for r in rows]), y[:, None, :], phase[:, None, :]
        )
    )
    assert costs.keys() == set(earlier["arms"]) - {"seven"}
    for k, (loss, cause) in costs.items():
        assert abs(loss.mean() - earlier["arms"][k]["brier"]) < 1e-12
        assert abs(cause[active].mean() - earlier["arms"][k]["causeBrier"]) < 1e-12
    paths = doc["paths"]
    changed = {}
    for k, cut in doc["cut"].items():
        assert [
            study.verify(a[k], c[k])
            for a, c in zip(paths[::2], paths[1::2], strict=True)
        ] == cut
        changed[k] = sum(
            v[k]["steps"] != r["steps"][:7] for v, r in zip(paths, rows, strict=True)
        )
        val = measure([v[k]["joint"] for v in paths])
        if k.endswith("_stale"):
            np.testing.assert_allclose(
                val, costs[k.removesuffix("_stale") + "_persist"], atol=1e-10, rtol=0
            )
        else:
            costs[k] = val

    def contrast(a, c):
        gain = costs[c][0] - costs[a][0]
        return study.choice.old.study.compare(gain, True) | {
            "phases": [float(gain[phase == i].mean()) for i in range(5)],
            "cause": float((costs[c][1] - costs[a][1])[active].mean()),
        }

    effects = {}
    for name in study.NAMES:
        effects[name] = {
            i + "_vs_" + j: contrast(name + "_" + i, name + "_" + j)
            for i, j in (
                ("both", "persist"),
                ("both", "feedback"),
                ("both", "budget"),
                ("budget", "persist"),
                ("feedback", "persist"),
            )
        }
        effects[name]["both_vs_active"] = contrast(name + "_both", "active")
    vs = {k: contrast(primary, k) for k in costs if k != primary}
    safe = min(vs["active"]["cause"], *vs["active"]["phases"][2:]) >= 0
    return {
        "run": 1309,
        "source": key,
        "primary": primary,
        "newTargets": 0,
        "pairs": 64,
        "changed": changed,
        "effects": effects,
        "vs": vs,
        "safe": safe,
        "pass": safe and all(v["pass"] for v in vs.values()),
        "brier": {k: float(v[0].mean()) for k, v in costs.items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    b.decoder.print_report(report(parser.parse_args().predictions))
