"""R5184. Train a shared three-phase table on two trials and score a third."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_coneverify as cone
import torch

from research.runtime.rtm_ternary_phase_trust import ElapsedPhaseTrust
from research.runtime.rtm_three_stage_trust import ThreeStageTrust

REG = "36e5f7a440b9fa036fb270566d8070049bd96497"
LOCK = "033e51ca4efda462f1cdf551cb351ca3ca444ff07ed75ddbce430495a40b6a65"
trial = cone.trial
cross = trial.cross
basis = cross.basis
witness = cone.witness
NAMES = ("product", "difference")


@torch.no_grad()
def runtime(panel, a, mode, cuts, x, product, gate_factory=None):
    common, ix, read, group, b, c = panel
    factory = gate_factory or (ThreeStageTrust if product else ElapsedPhaseTrust)
    gate = factory(cuts[:, 0])
    prob = torch.cat(((1 - x.sum(-1, keepdim=True)).clamp_min(0), x), -1)
    gate.logits.copy_(prob.clamp_min(torch.finfo(prob.dtype).tiny).log())
    r, k = group.T
    m = basis.MODES.index("relationOff" if mode == "off" else mode)
    values = []
    for seed in range(5):
        gate.thresholds.copy_(cuts[:, seed])
        u, v = [read[a, seed, m, i] for i in ix.T]
        values.append(gate.probabilities(common, u, v)[r, 1:])
    loss = basis.archive.fit.losses(torch.stack(values, 1), b[:, 1:], c[:, 1:, 1:])
    return b.new_zeros(24).index_add_(0, k, -loss)


def run(
    hold,
    expanded,
    targets,
    reads,
    a,
    mode,
    product,
    bank,
    certificates,
    *,
    gate_factory=None,
):
    train = [j for j in range(3) if j != hold]
    fit = [4 * j + h for j in train for h in range(4)]
    test = list(range(4 * hold, 4 * hold + 4))
    assert sorted(fit + test) == list(range(12))

    def data(index, cuts):
        return [cross.support.cells(expanded[h], reads[h], cuts) for h in index]

    if mode == "off":
        cuts, key = bank[hold]
    else:
        cuts = cross.pooled.calibration([reads[h] for h in fit])
        groups = [data(list(range(4 * j, 4 * j + 4)), cuts) for j in train]
        target = torch.cat([targets[j] for j in train])
        key = "-".join(
            [
                str(hold),
                basis.digest(target),
                *(basis.digest(p[1]) for g in groups for p in g),
            ]
        )
        if key not in certificates:
            certificates[key] = cone.certify(groups, target)
        if mode == "internal":
            bank[hold] = cuts, key
    solved = certificates[key]
    x = witness.point(solved["point"], 24, 9)
    held = data(test, cuts)
    raw = torch.stack([4 * witness.evaluate([p], x) for p in held])
    b, c = cross.support.aggregate(held)
    z = x.reshape(216, 5)
    value = ((b - (c @ z[..., None]).squeeze(-1)) * z).sum((-1, -2))
    error = float((raw.mean(0) - value).abs().max())
    if mode in ("internal", "off"):
        actual = torch.stack(
            [
                runtime(expanded[h], a, mode, cuts, x, product, gate_factory)
                for h in test
            ]
        )
        error = max(error, float((actual - raw).abs().max()))
    assert error < 1e-12
    margins = raw.mean(0) - targets[hold]
    return {
        "fit": fit,
        "test": test,
        "certificate": key,
        "cuts": cuts.tolist(),
        "error": error,
        "scores": raw.tolist(),
        "heldMargins": margins.tolist(),
        "missed": int((margins < 0).sum()),
    }


def report(folder):
    path = basis.t.path("5183-gate-coneverify.json")
    assert basis.t.sha(path) == LOCK
    meta, panels, expanded = cross.load(folder)
    keys = [f"R{v}/{k}" for v in meta["series"] for k in meta["keys"]]
    targets = [witness.targets(panels[j : j + 4], meta["keys"]) for j in (0, 4, 8)]
    main = np.array([k.endswith("/all") for k in keys])
    constants = []
    for _, _, _, group, b, c in panels:
        gain = b[:, -2:] - c.diagonal(dim1=-2, dim2=-1)[:, -2:]
        constants.append(b.new_zeros(24, 2).index_add_(0, group[:, 1], gain))
    constants = torch.stack(constants).numpy()
    certificates = {}
    results = {}
    for a, arm in enumerate(cross.ARMS):
        records = {}
        raw = {}
        for name in NAMES:
            product = name == "product"
            records[name] = {}
            bank = {}
            raw[name] = {"fixed": constants[:, :, 0], "odds": constants[:, :, 1]}
            for mode in cross.MODES:
                reads = trial.signals(
                    panels, a, "relationOff" if mode == "off" else mode, product
                )
                entry = [
                    run(
                        h,
                        expanded,
                        targets,
                        reads,
                        a,
                        mode,
                        product,
                        bank,
                        certificates,
                    )
                    for h in range(3)
                ]
                records[name][mode] = entry
                raw[name][mode] = np.concatenate([r["scores"] for r in entry])
                print(
                    arm,
                    name,
                    mode,
                    len(certificates),
                    [r["missed"] for r in entry],
                    file=sys.stderr,
                    flush=True,
                )
        stats = {
            name: cross.fit.previous.summarize(
                {
                    **raw[name],
                    **{
                        other: raw[other]["internal"]
                        for other in NAMES
                        if other != name
                    },
                },
                main,
            )
            for name in NAMES
        }
        results[arm] = {"records": records, **stats}
    return {
        "run": 5184,
        "registration": REG,
        "source": LOCK,
        "keys": keys,
        "clarabel": cone.clarabel.__version__,
        "controls": cross.fit.previous.CONTROLS,
        "certificates": certificates,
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
