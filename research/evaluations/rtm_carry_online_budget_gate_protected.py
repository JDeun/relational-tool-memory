"""R5181. Learn conservative early actions from a retained baseline and restore after a reread."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_twostage as stages
import torch

from research.runtime.rtm_two_stage_trust import TwoStageTrust

REG = "1494ed469bb06e883d0cd27407e4b180fb11ec6c"
LOCK = stages.LOCK
prior = stages.prior
cross = prior.cross
basis = cross.basis
MID = stages.MID
POST = prior.POST
EARLY = ~(MID | POST)
NAMES = ("protected", "unguarded", "baseline", "retainEarly", "retainBoth")
TOL = 1e-14


def limits(d, v):
    return torch.where(
        (d > TOL) & (v > 0), d / (2 * torch.where(v > 0, v, 1.0)), 0.0
    ).clamp(0, 1)


def learn(training, validation, main):
    def terms(groups):
        return [
            torch.stack(q)
            for q in zip(
                *[
                    (b[:, EARLY], c[:, EARLY].diagonal(dim1=-2, dim2=-1))
                    for b, c in groups
                ],
                strict=True,
            )
        ]

    d, v = [x[:, main].mean((0, 1)) for x in terms(training)]
    ratio = torch.where(v > 0, d / (2 * torch.where(v > 0, v, 1.0)), 0.0).clamp(0, 1)
    gain, index = ((d - v * ratio) * ratio).max(-1)
    amount = ratio.gather(1, index[:, None]).squeeze(1)
    d, v = [
        x.gather(-1, index[None, None, :, None].expand(*x.shape[:-1], 1)).squeeze(-1)
        for x in terms(validation)
    ]
    assert (v >= 0).all()
    cap = limits(d[:, main].mean(1), v[:, main].mean(1)).amin(0)
    unguarded = torch.where(gain > TOL, torch.minimum(amount, cap), 0.0)
    gd, gv = d[:, ~main], v[:, ~main]
    safe = torch.where(
        gv > 0, gd / torch.where(gv > 0, gv, 1.0), (gd >= 0).to(gd.dtype)
    ).clamp(0, 1)
    protected = torch.minimum(unguarded, safe.amin((0, 1)))
    floor = float(((gd - protected * gv) * protected).min())
    assert floor >= -1e-12 and (protected <= unguarded).all()
    return index + 1, protected, unguarded, floor


def calibrate(info, expanded, train, valid, main, late):
    cuts = cross.pooled.calibration([info[h] for g in train for h in g])
    assert cuts[2].tolist() == late["cuts"][2]

    def collect(groups):
        return [
            cross.support.aggregate(
                [cross.support.cells(expanded[h], info[h], cuts) for h in g]
            )
            for g in groups
        ]

    first, safe, full, floor = learn(collect(train), collect(valid), main)
    act = torch.zeros(216, dtype=torch.long)
    act[EARLY] = first
    act[POST] = torch.tensor(late["action"])
    t = cuts.new_zeros(216)
    t[EARLY] = safe
    t[POST] = cuts.new_tensor(late["amount"])
    return cuts, act, t, full, floor


def tables(plan):
    _, act, t, full, _ = plan
    z = prior.prev.table(act, t)
    z[EARLY] = torch.nn.functional.one_hot(act[EARLY] - 1, 5) * t[EARLY, None]
    unguarded = z.clone()
    unguarded[EARLY] = torch.nn.functional.one_hot(act[EARLY] - 1, 5) * full[:, None]
    waiting = z.clone()
    waiting[~POST] = 0
    early = z.clone()
    early[EARLY] = 0
    baseline = early.clone()
    baseline[EARLY, 4] = 1
    return dict(zip(NAMES, (z, unguarded, baseline, early, waiting), strict=True))


def runtime(panel, a, mode, plan):
    common, ix, read, group, b, c = panel
    cuts, act, t, _, _ = plan
    gate = TwoStageTrust(cuts[:, 0], t.view(24, 9))
    gate.logits.fill_(-1000.0).view(216, 6).scatter_(1, act[:, None], 0.0)
    m = basis.MODES.index("relationOff" if mode == "off" else mode)
    r, k = group.T
    prob = []
    for j in range(5):
        gate.thresholds.copy_(cuts[:, j])
        u, v = [read[a, j, m, i] for i in ix.T]
        p = gate.probabilities(common, u, v)
        assert p.min() >= 0 and float((p.sum(-1) - 1).abs().max()) < 1e-12
        prob.append(p[r, 1:])
    loss = basis.archive.fit.losses(torch.stack(prob, 1), b[:, 1:], c[:, 1:, 1:])
    return b.new_zeros(24).index_add_(0, k, -loss)


def policy(i, info, expanded, a, mode, bank, main, old):
    train, valid, test = cross.split(*divmod(i, 2))
    source = "internal" if mode == "off" else mode
    entry = old[source][i]
    assert (
        train == entry["train"]
        and valid == entry["validation"]
        and test == entry["test"]
    )
    if mode == "off":
        plan = bank[i]
    else:
        plan = calibrate(info, expanded, train, valid, main, entry["plans"]["product"])
        if mode == "internal":
            bank[i] = plan
    cuts, action, t, full, floor = plan
    held = [cross.support.cells(expanded[h], info[h], cuts) for h in test]
    b, c = [
        torch.stack(x)
        for x in zip(*(cross.fit.ternary.compress(p, 24) for p in held), strict=True)
    ]
    scores = {}
    errors = []
    for name, z in tables(plan).items():
        value = ((b - (c @ z[..., None]).squeeze(-1)) * z).sum((-1, -2))
        scores[name] = value.tolist()
        if name == "protected":
            raw = torch.stack(
                [4 * cross.witness.evaluate([p], z.view(24, 9, 5)) for p in held]
            )
            errors.append(float((raw - value).abs().max()))
            if mode in ("internal", "off"):
                actual = torch.stack(
                    [runtime(expanded[h], a, mode, plan) for h in test]
                )
                errors.append(float((actual - raw).abs().max()))
    reference = b.new_tensor(old[mode][i]["scores"]["product"])
    errors.append(float((b.new_tensor(scores["baseline"]) - reference).abs().max()))
    assert max(errors) < 1e-12
    return {
        "test": test,
        "scores": scores,
        "error": max(errors),
        "floor": floor,
        "cuts": cuts.tolist(),
        "action": action.tolist(),
        "t": t.tolist(),
        "unguarded": full.tolist(),
    }


@torch.no_grad()
def report(folder):
    path = basis.t.path("5177-gate-reinforcement.json")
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
            info = stages.signals(
                panels, a, "relationOff" if mode == "off" else mode, True
            )
            records[mode] = [
                policy(i, info, expanded, a, mode, bank, main, old["records"])
                for i in range(6)
            ]
            print(arm, mode, file=sys.stderr, flush=True)
        stats = prior.prev.fraction.summarize(
            records, old["product"], np.tile(main.numpy(), 3), NAMES
        )
        for mode in cross.MODES:
            np.testing.assert_allclose(
                stats["baseline"]["means"][mode],
                old["product"]["means"][mode],
                atol=1e-12,
                rtol=0,
            )
        results[arm] = {"records": records, **stats}
    return {
        "run": 5181,
        "registration": REG,
        "source": LOCK,
        "keys": ref["keys"],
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
