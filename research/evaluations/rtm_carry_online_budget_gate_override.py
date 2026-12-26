"""R5172. Require validated value over a memory-free decision before overriding it."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_fraction as fraction
import torch

REG = "91971b10e353640cedb7e1c5755fce45e5b4ce38"
LOCK = "b08ba307e2d7b7a9f7b2b148af88a06d44592a9d61c9a82979ef747fe5be6fe6"
cross = fraction.cross
basis = cross.basis
NAMES = ("parent", "detail", "selected")
TOL = 1e-14


def directions(data, main, parent):
    b, c = [v[main].mean(0) for v in data]
    if parent:
        b = b.reshape(24, 9, 5).sum(1)
        c = c.reshape(24, 9, 5, 5).sum(1)
    # First four coordinates are fast/cause/outcome/fixed. Retain is the origin.
    vector = torch.cat((b.new_zeros(1, 5), torch.eye(5, dtype=b.dtype)[:4]))
    delta = vector.clone()
    delta[:, 4] -= 1
    d = (b - c[..., 4, :] - c[..., 4]) @ delta.T
    v = ((delta @ c) * delta).sum(-1)
    assert float(v.min()) >= -1e-14
    return d, v.clamp_min(0)


def learn(train, valid, main, parent):
    d, v = [
        torch.stack(xs).mean(0)
        for xs in zip(*(directions(g, main, parent) for g in train), strict=True)
    ]
    ratio = torch.where(v > 0, d / (2 * torch.where(v > 0, v, 1.0)), 0.0).clamp(0, 1)
    benefit, action = ((d - v * ratio) * ratio).max(-1)
    amount = ratio.gather(1, action[:, None]).squeeze(-1)
    vd, vv = [
        torch.stack(xs)
        for xs in zip(*(directions(g, main, parent) for g in valid), strict=True)
    ]
    limit = fraction.conservative(vd, vv).gather(1, action[:, None]).squeeze(-1)
    t = torch.where(benefit > TOL, torch.minimum(amount, limit), 0.0)
    if parent:
        return action.repeat_interleave(9), t.repeat_interleave(9)
    return action, t


def table(action, amount):
    z = torch.nn.functional.one_hot(action, 6).to(amount)
    z = z * amount[:, None]
    z[:, 5] += 1 - amount
    assert z.min() >= 0 and (z.sum(-1) - 1).abs().max() < 1e-14
    return z[:, 1:]


def choice(train, valid, main):
    parent = learn(train, valid, main, True)
    detail = learn(train, valid, main, False)
    delta = []
    for b, c in valid:
        gains = [
            cross.support.difference(b, c, table(*params))[0][main].mean(0)
            for params in (parent, detail)
        ]
        delta.append(gains[1] - gains[0])
    evidence = torch.stack(delta)
    mask = (evidence > TOL).all(0)
    selected = tuple(
        torch.where(mask, x, y) for x, y in zip(detail, parent, strict=True)
    )
    return dict(zip(NAMES, (parent, detail, selected), strict=True)), mask, evidence


def calibrate(panels, expanded, main, a, mode, entry):
    train, valid = entry["train"], entry["validation"]
    reads = cross.read(panels, [i for g in train for i in g], a, mode)
    cuts = cross.pooled.calibration(reads)
    assert cuts.tolist() == entry["cuts"]

    def collect(groups):
        return [
            cross.support.aggregate(cross.rows(panels, expanded, g, a, mode, cuts))
            for g in groups
        ]

    return cuts, *choice(collect(train), collect(valid), main)


def evaluate(rows, rules):
    b, c = cross.support.aggregate(rows)
    scores = {}
    errors = []
    for name, params in rules.items():
        z = table(*params)
        x = ((b - (c @ z[..., None]).squeeze(-1)) * z).sum((-1, -2))
        raw = torch.stack(
            [4 * cross.witness.evaluate([p], z.reshape(24, 9, 5)) for p in rows]
        )
        errors.append(float((x - raw.mean(0)).abs().max()))
        scores[name] = raw
    assert max(errors) < 1e-12
    return scores, max(errors)


def policy(panels, expanded, main, a, mode, i, ref, bank):
    source = "internal" if mode == "off" else mode
    entry = ref["records"][source][i]
    train, valid, test = cross.split(*divmod(i, 2))
    assert (
        entry["train"] == train
        and entry["validation"] == valid
        and entry["test"] == test
    )
    if mode == "off":
        cuts, rules = bank[i]
        rec = {"source": source}
    else:
        cuts, rules, mask, evidence = calibrate(panels, expanded, main, a, mode, entry)
        if mode == "internal":
            bank[i] = cuts, rules
        if mode == "relationOff":
            assert not mask.any()
        rec = {
            "mask": mask.nonzero().flatten().tolist(),
            "evidence": evidence.tolist(),
            "weights": {k: [x.tolist(), y.tolist()] for k, (x, y) in rules.items()},
        }
    held = cross.rows(panels, expanded, test, a, mode, cuts)
    scores, error = evaluate(held, rules)
    action, t = rules["selected"]
    # A deterministic action in float64. Trust assigns the rest to the odds rule.
    logits = (
        t.new_full((216, 6), -1000.0)
        .scatter_(1, action[:, None], 0.0)
        .reshape(24, 9, 6)
    )
    raw = torch.stack(
        [fraction.runtime.score(expanded[j], a, mode, logits, cuts, t) for j in test]
    )
    check = float((raw - scores["selected"]).abs().max())
    assert check < 1e-12
    rec.update(
        {
            "test": test,
            "scores": {k: v.tolist() for k, v in scores.items()},
            "error": error,
            "runtimeError": check,
        }
    )
    return rec


@torch.no_grad()
def report(folder):
    p = basis.t.path("5170-gate-crossfit.json")
    prev = basis.t.path("5171-gate-fraction.json")
    assert basis.t.sha(p) == fraction.runtime.LOCK and basis.t.sha(prev) == LOCK
    doc = json.loads(p.read_text())
    meta, panels, expanded = cross.load(folder)
    main = torch.tensor([k.endswith("/all") for k in meta["keys"]])
    results = {}
    for a, arm in enumerate(cross.ARMS):
        records = {}
        bank = {}
        ref = doc["results"][arm]
        for mode in cross.MODES:
            records[mode] = [
                policy(panels, expanded, main, a, mode, i, ref, bank) for i in range(6)
            ]
            print(arm, mode, file=sys.stderr, flush=True)
        stats = fraction.summarize(
            records, ref["separate"], np.tile(main.numpy(), 3), NAMES
        )
        common = stats["parent"]["means"]["internal"]
        for mode in cross.MODES:
            np.testing.assert_allclose(
                stats["parent"]["means"][mode], common, rtol=0, atol=1e-12
            )
        np.testing.assert_allclose(
            stats["selected"]["means"]["relationOff"], common, rtol=0, atol=1e-12
        )
        results[arm] = {"records": records, **stats}
    for name in NAMES:
        for mode in ("direct", "relationOff", "mlp", "untied"):
            np.testing.assert_array_equal(
                results["Qwen4388"][name]["means"][mode],
                results["Gemma4388"][name]["means"][mode],
            )
    return {
        "run": 5172,
        "registration": REG,
        "source": LOCK,
        "splits": fraction.runtime.LOCK,
        "keys": doc["keys"],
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
