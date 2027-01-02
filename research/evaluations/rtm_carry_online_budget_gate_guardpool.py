"""R5182. Pool within each validation guard when choosing the first revision."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_protected as prev
import scipy
import torch
from scipy.optimize import linprog

REG = "113cc744c5c4119adeaccf037494ff62a2da9937"
LOCK = "56cdb8823ea4b176208948679e38a6959d2d8562b7e7eb51ddef3fffb2063a96"
cross = prev.cross
basis = cross.basis
EARLY = prev.EARLY
NAMES = ("pooled", "protected", "unguarded", "baseline")


def allocate(training, validation, main, action, full):
    def terms(groups):
        indices = (action[EARLY] - 1).expand(24, -1).unsqueeze(-1)
        return [
            torch.stack(xs)
            for xs in zip(
                *[
                    (
                        b[:, EARLY].gather(2, indices).squeeze(-1),
                        c[:, EARLY]
                        .diagonal(dim1=-2, dim2=-1)
                        .gather(2, indices)
                        .squeeze(-1),
                    )
                    for b, c in groups
                ],
                strict=True,
            )
        ]

    td, tv = terms(training)
    objective = ((td - tv * full) * full)[:, main].mean((0, 1))
    d, v = [x[:, ~main].reshape(40, -1) for x in terms(validation)]
    assert v.min() >= 0
    guards = (d - v * full) * full
    # Scale each inequality without changing its feasible set.
    scale = guards.abs().amax(1, keepdim=True)
    constraints = guards / torch.where(scale > 0, scale, 1.0)
    objective_scale = float(objective.abs().max()) or 1.0
    opt = linprog(
        -objective.numpy() / objective_scale,
        A_ub=-constraints.numpy(),
        b_ub=np.zeros(40),
        bounds=[(0.0, float(x > 0)) for x in full],
        method="highs-ds",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    assert opt.success, opt.message
    fraction = full.new_tensor(opt.x).clamp(0, 1)
    chosen = full * fraction
    linear = guards @ fraction
    actual = ((d - v * chosen) * chosen).sum(1)
    gap = (v * full.square() * fraction * (1 - fraction)).sum(1)
    assert (actual - linear - gap).abs().max() < 1e-12 and min(
        linear.min(), actual.min()
    ) >= -1e-12
    assert abs(float(objective @ fraction) + opt.fun * objective_scale) < 1e-12
    return chosen, {
        "lambda": fraction.tolist(),
        "guard": actual.tolist(),
        "linear": linear.tolist(),
        "training": float(objective @ fraction),
    }


def policy(i, info, expanded, a, mode, bank, main, old):
    train, valid, test = cross.split(*divmod(i, 2))
    entry = old[mode][i]
    assert entry["test"] == test
    cuts = torch.tensor(entry["cuts"], dtype=torch.float64)
    action = torch.tensor(entry["action"])
    t = cuts.new_tensor(entry["t"])
    full = cuts.new_tensor(entry["unguarded"])
    if mode == "off":
        chosen, proof = bank[i]
        for key in ("action", "cuts", "t", "unguarded"):
            assert entry[key] == old["internal"][i][key]
    else:

        def collect(groups):
            return [
                cross.support.aggregate(
                    [cross.support.cells(expanded[h], info[h], cuts) for h in g]
                )
                for g in groups
            ]

        chosen, proof = allocate(collect(train), collect(valid), main, action, full)
        if mode == "internal":
            bank[i] = chosen, proof
    t[EARLY] = chosen
    plan = cuts, action, t, full, None
    z = prev.tables(plan)["protected"]
    held = [cross.support.cells(expanded[h], info[h], cuts) for h in test]
    b, c = cross.support.aggregate(held)
    avg = ((b - (c @ z[..., None]).squeeze(-1)) * z).sum((-1, -2))
    scores = torch.stack(
        [4 * cross.witness.evaluate([p], z.reshape(24, 9, 5)) for p in held]
    )
    error = float((scores.mean(0) - avg).abs().max())
    if mode in ("internal", "off"):
        runtime = torch.stack([prev.runtime(expanded[h], a, mode, plan) for h in test])
        error = max(error, float((runtime - scores).abs().max()))
    assert error < 1e-12
    return {
        "test": test,
        "proof": proof if mode != "off" else {"source": "internal"},
        "t": chosen.tolist(),
        "error": error,
        "scores": {
            "pooled": scores.tolist(),
            **{k: entry["scores"][k] for k in NAMES[1:]},
        },
    }


@torch.no_grad()
def report(folder):
    path = basis.t.path("5181-gate-protected.json")
    assert basis.t.sha(path) == LOCK
    ref = json.loads(path.read_text())
    meta, panels, expanded = cross.load(folder)
    main = torch.tensor([k.endswith("/all") for k in meta["keys"]])
    results = {}
    for a, arm in enumerate(cross.ARMS):
        old = ref["results"][arm]
        records = {}
        bank = {}
        for mode in cross.MODES:
            info = prev.stages.signals(
                panels, a, "relationOff" if mode == "off" else mode, True
            )
            records[mode] = [
                policy(i, info, expanded, a, mode, bank, main, old["records"])
                for i in range(6)
            ]
            print(arm, mode, file=sys.stderr, flush=True)
        stats = prev.prior.prev.fraction.summarize(
            records, old["protected"], np.tile(main.numpy(), 3), NAMES
        )
        for key in NAMES[1:]:
            for mode in cross.MODES:
                np.testing.assert_array_equal(
                    stats[key]["means"][mode], old[key]["means"][mode]
                )
        results[arm] = {"records": records, **stats}
    return {
        "run": 5182,
        "registration": REG,
        "source": LOCK,
        "keys": ref["keys"],
        "scipy": scipy.__version__,
        "controls": cross.fit.previous.CONTROLS,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(report(args.folder), sort_keys=True, allow_nan=False))
