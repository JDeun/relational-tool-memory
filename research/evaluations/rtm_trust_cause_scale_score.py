"""R1781. Attribute the R1775 to R1778 loss change across all six orders."""

import json
import sys
from itertools import permutations, product

import numpy as np
import rtm_trust_cause_agreement_score as base
import rtm_trust_cause_scale_cross as trial
import torch

fit, reader, audit = trial.fit, trial.reader, base.audit
REFS = (
    "1eae3ff460a5881b2756944b05bdb973c91296db24c306537fa7e0d0281cf73e",
    "74746a08ca51ae91413bbc2f240d25def045c06620dfb5e6bbed7d3c377d404f",
)
FACTORS = ("refit", "previous", "current")


def decompose(cube):
    assert cube.shape == (2, 2, 2) and np.isfinite(cube).all()
    orders = {}
    for order in permutations(range(3)):
        pos = [0, 0, 0]
        step = np.zeros(3)
        for k in order:
            value = cube[tuple(pos)]
            pos[k] = 1
            step[k] = cube[tuple(pos)] - value
        orders["-".join(FACTORS[k] for k in order)] = step
    diff = float(cube[1, 1, 1] - cube[0, 0, 0])
    a = np.stack(list(orders.values()))
    np.testing.assert_allclose(a.sum(1), diff, atol=1e-12, rtol=0)
    avg = a.mean(0)
    assert abs(avg.sum() - diff) < 1e-12
    inputs = float(avg[1:].sum())
    return {
        "lossByRefitPreviousCurrent": cube.tolist(),
        "total": diff,
        "contributions": dict(zip(FACTORS, avg.tolist(), strict=True)),
        "inputs": inputs,
        "predictedSignAndOrder": bool(inputs > max(0, avg[0])),
        "perOrder": {k: v.tolist() for k, v in orders.items()},
    }


def report(key):
    assert reader.sha(trial.PATH) == key
    refs = []
    for label, expected in zip(
        ("1775-consecutive", "1778-normalized"), REFS, strict=True
    ):
        path = reader.root / f"rtm-autoresearch-{label}.json"
        assert reader.sha(path) == expected
        refs.append(json.loads(path.read_bytes())["panels"])
    items, held = reader.inputs()
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert tuple(f["locks"]) == trial.LOCKS and tuple(f["kinds"]) == trial.KINDS
        p, policy = f["prob"], f["policy"]
        errors = trial.verify(p, held[3][:2], held[1] < 1)
        np.testing.assert_array_equal(errors, f["errors"])
    _, index, y, valid, groups, _ = audit.timing.inputs()
    np.testing.assert_array_equal(index, held[1])
    np.testing.assert_array_equal(policy, groups[1][2]["direct"])
    m = fit.moments(fit.coefficients(index, held[2], policy))
    phase = []
    for item in items["entries"]:
        arc = reader.panel.b.fresh.read(fit.grade.audit.seal.target(item["version"]))
        phase.append(fit.grade.audit.trial.decode(item, arc, groups[0][1]["seal"])[1])
    phase = np.stack(phase).reshape(y.shape)
    losses = np.empty((2, 2, 2, 2, *y.shape))
    for ix in product(range(2), repeat=4):
        losses[ix] = base.costs(p[ix], y, m)
    panels = {}
    for name, start in (("usual", 0), ("shifted", 128)):
        mask = np.zeros_like(y, dtype=bool)
        mask[start : start + 128] = valid[start : start + 128, None]
        assert mask.sum() == 4096
        rows = {}
        for slice_name, chosen in (
            ("all", mask),
            ("changedRule", mask & (phase == 1)),
            ("inspectionFault", mask & (phase == 2)),
        ):
            cubes = losses[..., chosen].mean(-1)
            if slice_name == "all":
                for i, ref in enumerate(refs):
                    for j, k in enumerate(trial.KINDS):
                        assert abs(cubes[j, i, i, i] - ref[name]["brier"][k]) < 1e-12
            rows[slice_name] = {
                "n": int(chosen.sum()),
                **{k: decompose(cubes[j]) for j, k in enumerate(trial.KINDS)},
            }
        panels[name] = rows
    return {
        "run": 1781,
        "exploratory": True,
        "newTargets": 0,
        "source": key,
        "endpointRefs": REFS,
        "errors": errors.tolist(),
        "factorOrder": FACTORS,
        "predictionHeld": all(
            v["changedRule"]["internal"]["predictedSignAndOrder"]
            for v in panels.values()
        ),
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
