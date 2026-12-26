"""R5177. Compare matched readers only after a relation has been read again."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_override as prev
import torch

from research.runtime.rtm_reinforcement_trust import ReinforcementTrust

REG = "ea41b9deab5637a9faacf4617b40679ba78cc48e"
LOCK = "6e120b4f0c722a8193f30b1317d3aa7dc3c8318e54fee31f86d895dc11bca288"
cross = prev.cross
basis = cross.basis
NAMES = ("product", "difference", "initial", "current")
POST = (torch.arange(216) // 9 % 12) // 4 == 2


def signals(panel, a, mode):
    common, ix, read, *_ = panel
    m = basis.MODES.index("relationOff" if mode == "off" else mode)
    u, v = [read[a, :, m, i].transpose(0, 1) for i in ix.T]
    state = cross.fit.ternary.Gate.state(common)
    return {
        name: (state, torch.where((state // 4 == 2)[:, None, None], x, 0.0))
        for name, x in zip(NAMES, (u * (v - u), v - u, u, v), strict=True)
    }


def runtime(panel, a, mode, plan):
    common, ix, read, group, b, c = panel
    m = basis.MODES.index("relationOff" if mode == "off" else mode)
    cuts, action, t = plan
    gate = ReinforcementTrust(cuts[:, 0], t.reshape(24, 9))
    gate.logits.fill_(-1000.0).view(216, 6).scatter_(1, action[:, None], 0.0)
    r, k = group.T
    prob = []
    for j in range(5):
        gate.thresholds.copy_(cuts[:, j])
        u, v = [read[a, j, m, i] for i in ix.T]
        p = gate.probabilities(common, u, v)
        assert p.min() >= 0 and float((p.sum(-1) - 1).abs().max()) < 1e-12
        assert (p[common[:, 3] == 0, 5] == 1).all()
        prob.append(p[r, 1:])
    loss = basis.archive.fit.losses(torch.stack(prob, 1), b[:, 1:], c[:, 1:, 1:])
    return b.new_zeros(24).index_add_(0, k, -loss)


def parts(panel):
    common, _, _, group, b, c = panel
    state = ReinforcementTrust.state(common)
    r, k = group.T
    after = common[r, 3] == 1
    odds = b[:, -1] - c[:, -1, -1]
    early = odds.new_zeros(24).index_add_(0, k[~after], odds[~after])
    full = odds.new_zeros(24).index_add_(0, k, odds)
    return state, group[after], b[after, 1:], c[after, 1:, 1:], early, full


def rows(panel, read, cuts):
    state, group, b, c, _, _ = panel
    code, signal = read
    idx = cross.fit.ternary.Gate.index(signal, cuts[code // 4])
    q = torch.nn.functional.one_hot(idx, 9).to(signal.dtype).repeat(2, 1, 1)
    assert torch.equal(state % 12, code.repeat(2))
    return state, q, group, b, c


def fit(train, valid, data, reads, main):
    cuts = cross.pooled.calibration([reads[h] for g in train for h in g])

    def collect(groups):
        return [
            cross.support.aggregate([rows(data[h], reads[h], cuts) for h in g])
            for g in groups
        ]

    action, t = prev.learn(collect(train), collect(valid), main, False)
    assert not t[~POST].any()
    return cuts, action, t


def policy(i, data, expanded, info, a, mode, bank, main):
    train, valid, test = cross.split(*divmod(i, 2))
    scores = {}
    errors = []
    plans = {}
    export = {}
    for name in NAMES:
        reads = [x[name] for x in info]
        plan = bank[i][name] if mode == "off" else fit(train, valid, data, reads, main)
        plans[name] = plan
        cuts, action, t = plan
        z = prev.table(action, t)
        held = [rows(data[h], reads[h], cuts) for h in test]
        b, c = cross.support.aggregate(held)
        compressed = ((b - (c @ z[..., None]).squeeze(-1)) * z).sum((-1, -2))
        early = torch.stack([data[h][4] for h in test])
        raw = torch.stack(
            [4 * cross.witness.evaluate([p], z.reshape(24, 9, 5)) for p in held]
        )
        errors.append(float((raw.mean(0) - compressed).abs().max()))
        scores[name] = (raw + early).tolist()
        if mode != "off":
            export[name] = {
                "cuts": cuts.tolist(),
                "action": action[POST].tolist(),
                "amount": t[POST].tolist(),
            }
    if mode == "internal":
        bank[i] = plans
    check = None
    if mode in ("internal", "off"):
        actual = torch.stack(
            [runtime(expanded[h], a, mode, plans["product"]) for h in test]
        )
        check = float((actual - actual.new_tensor(scores["product"])).abs().max())
        assert check < 1e-12
    assert max(errors) < 1e-12
    return {
        "test": test,
        "train": train,
        "validation": valid,
        "plans": export,
        "scores": scores,
        "error": max(errors),
        "runtimeError": check,
    }


@torch.no_grad()
def report(folder):
    path = basis.t.path("5176-gate-poolphase.json")
    assert basis.t.sha(path) == LOCK
    doc = json.loads(path.read_text())
    meta, panels, expanded = cross.load(folder)
    data = [parts(p) for p in expanded]
    main = torch.tensor([k.endswith("/all") for k in meta["keys"]])
    results = {}
    odds = torch.stack([p[5] for p in data]).reshape(3, 4, 24).mean(1).flatten()
    for a, arm in enumerate(cross.ARMS):
        ref = doc["results"][arm]["phase"]
        np.testing.assert_allclose(
            odds.numpy(), ref["means"]["odds"], rtol=0, atol=1e-12
        )
        records = {}
        bank = {}
        for mode in cross.MODES:
            info = [signals(p, a, mode) for p in panels]
            records[mode] = [
                policy(i, data, expanded, info, a, mode, bank, main) for i in range(6)
            ]
            print(arm, mode, file=sys.stderr, flush=True)
        stats = prev.fraction.summarize(records, ref, np.tile(main.numpy(), 3), NAMES)
        for name in NAMES:
            np.testing.assert_array_equal(
                stats[name]["means"]["relationOff"],
                stats["product"]["means"]["relationOff"],
            )
        results[arm] = {"records": records, **stats}
    for name in NAMES:
        for mode in ("direct", "relationOff", "mlp", "untied"):
            np.testing.assert_array_equal(
                results["Qwen4388"][name]["means"][mode],
                results["Gemma4388"][name]["means"][mode],
            )
    return {
        "run": 5177,
        "registration": REG,
        "source": LOCK,
        "keys": doc["keys"],
        "controls": cross.fit.previous.CONTROLS,
        "post": POST.nonzero().flatten().tolist(),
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
