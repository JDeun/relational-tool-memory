"""R1313. Compare first-disagreement decisions and bound all single cuts."""

import argparse
import json

import numpy as np
import rtm_trust_reroute as study
import rtm_trust_reserve_score as prev
import rtm_trust_route_gate as gate
import rtm_trust_route_score as bound
import torch

b, plan, old = study.b, study.plan, prev.old
primary = gate.PRIMARY


def controls(key):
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

    ref = json.loads(
        (study.reserve.win.root / "rtm-autoresearch-1309-reroute.json").read_bytes()
    )
    assert ref["source"] == key and costs.keys() == ref["brier"].keys()
    for k, (loss, _) in costs.items():
        assert abs(loss.mean() - ref["brier"][k]) < 1e-12
    routes = {
        k.replace("_stale", "_persist"): [study.digest(row[k]) for row in paths]
        for k in doc["cut"]
    }
    return costs, phase, routes


def report(key):
    data = b.fresh.read(gate.PATH)
    raw = b.fresh.read(gate.route.PATH)
    assert study.digest(data) == key and study.digest(raw) == data["grid"] == gate.LOCK
    costs, phase, routes = controls(gate.route.LOCK)
    bench = min(v[0].mean() for v in costs.values())
    ok = np.array(raw["grid"])[..., 0].astype(bool)
    names = [k.replace("_stale", "_persist") for k in raw["names"]]
    table = {}
    for i, a in enumerate(names[:4]):
        for j, c in enumerate(names[4:], 4):
            cols = np.array([i, j])
            x, z = costs[a][0].mean(1), costs[c][0].mean(1)
            series = np.stack([x, z], 1).reshape(64, 2, 2)
            upper = bound.best(series, ok[:, cols][:, :, cols], float(bench))
            cuts = {}
            for feature, entries in data["sweep"].items():
                flags = np.asarray([v[2] for v in entries], dtype=bool)
                errors = np.where(flags, x, z).mean(1)
                best = int(errors.argmin())
                assert upper["loss"]["causal"] <= errors[best] + 1e-12
                cuts[feature] = {
                    "gain": float(bench - errors[best]),
                    "cut": entries[best][:2],
                    "loss": errors.tolist(),
                }
            table[a + "+" + c] = {"bound": upper["vsBest"]["causal"], "cuts": cuts}
            if j == i + 4:
                for name, flags in data["fixed"].items():
                    k = list(study.MODES)[i] + "_" + name
                    routes[k] = [
                        routes[a if flag else c][idx] for idx, flag in enumerate(flags)
                    ]
                    costs[k] = tuple(
                        np.where(np.asarray(flags)[:, None], left, right)
                        for left, right in zip(costs[a], costs[c], strict=True)
                    )
    active = np.isin(phase, [1, 2])
    loss, cause = costs[primary]
    vs = {}
    same = []
    for k, (l, r) in costs.items():
        if k == primary:
            continue
        if routes.get(k) == routes[primary]:
            assert np.max(abs(loss - l)) < 1e-12 and np.max(abs(cause - r)) < 1e-12
            same.append(k)
            continue
        gain = l - loss
        vs[k] = study.choice.old.study.compare(gain, True) | {
            "phases": [float(gain[phase == i].mean()) for i in range(5)],
            "cause": float((r - cause)[active].mean()),
        }
    safe = min(vs["active"]["cause"], *vs["active"]["phases"][2:]) >= 0
    return {
        "run": 1313,
        "source": key,
        "primary": primary,
        "newTargets": 0,
        "pairs": 64,
        "brier": {k: float(l.mean()) for k, (l, _) in costs.items()},
        "equivalent": same,
        "vs": vs,
        "safe": safe,
        "pass": safe and all(v["pass"] for v in vs.values()),
        "oracle": table,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", required=True)
    b.decoder.print_report(report(parser.parse_args().gate))
