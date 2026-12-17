"""R1320. Joint-site comparisons against the complete frozen timing-gate panel."""

import argparse
import json

import numpy as np
import rtm_trust_joint_read as study
import rtm_trust_route_gate_score as old
import torch

b, plan, digest = study.b, study.plan, study.digest
GATE = "6ca4e87f04157d371ee8cdef0421c468e363e2e7f7ac6064523a984fd336d7ce"


def controls():
    gate = b.fresh.read(old.gate.PATH)
    assert digest(gate) == GATE
    costs, phase, _ = old.controls(old.gate.route.LOCK)
    for mode in ("persist", "feedback", "budget", "both"):
        a, c = (costs[n + "_" + mode] for n in ("conflict", "risk_25"))
        for key, flags in gate["fixed"].items():
            label = ("stale" if mode == "persist" else mode) + "_" + key
            costs[label] = tuple(
                np.where(np.asarray(flags)[:, None], x, z)
                for x, z in zip(a, c, strict=True)
            )
    earlier = json.loads(
        (study.sites.root / "rtm-autoresearch-1313-gate.json").read_bytes()
    )
    assert (
        earlier["source"] == GATE
        and costs.keys() == earlier["brier"].keys()
        and len(costs) == 62
    )
    for k, (v, _) in costs.items():
        assert abs(v.mean() - earlier["brier"][k]) < 1e-12
    return costs, phase


def report(key):
    doc = b.fresh.read(study.PATH)
    choices = b.fresh.read(study.sites.PATH)
    assert (
        digest(doc) == key
        and doc["source"] == study.LOCK
        and digest(choices) == study.cap.LOCK
    )
    costs, phase = controls()
    _, y, actual = plan.age.controls()["pairs"]
    np.testing.assert_array_equal(actual.reshape(128, 64), phase)

    def add(k, z, ref=None):
        loss = old.old.measures(np.array(z), y.reshape(128, 64), phase)
        if ref is not None:
            np.testing.assert_allclose(loss, costs[ref], rtol=0, atol=1e-10)
        else:
            assert k not in costs
            costs[k] = loss

    for name in study.sites.ARMS:
        add(
            name + "_eight",
            [r["arms"][name]["joint"] for r in choices["entries"]],
            name if name in ("active", "value") else None,
        )
    for name, cut in doc["cut"].items():
        rows = [r[name] for r in doc["paths"]]
        assert cut == [
            study.prior.verify(a, c) for a, c in zip(rows[::2], rows[1::2], strict=True)
        ]
        ref = {
            "active_risk": "risk_25_persist",
            "active_conflict": "conflict_persist",
        }.get(name)
        add(name, [r["joint"] for r in rows], ref)
    primary = study.sites.PRIMARY
    loss, reason = costs[primary]
    mask = np.isin(phase, [1, 2])
    vs = {}
    for name, (v, c) in costs.items():
        if name == primary:
            continue
        d = v - loss
        vs[name] = study.choice.old.study.compare(d, True) | {
            "cause": float((c - reason)[mask].mean()),
            "phases": [float(d[phase == i].mean()) for i in range(5)],
        }
    safe = min(vs["active"]["cause"], *vs["active"]["phases"][2:]) >= 0
    return {
        "run": 1320,
        "primary": primary,
        "source": key,
        "newTargets": 0,
        "eligible": False,
        "brier": {k: float(v[0].mean()) for k, v in costs.items()},
        "vs": vs,
        "safe": safe,
        "pass": safe and all(v["pass"] for v in vs.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    b.decoder.print_report(report(parser.parse_args().predictions))
