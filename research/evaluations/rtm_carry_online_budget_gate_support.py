"""R5169. Require positive local evidence in both training trials before reuse."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_clockfit as clockfit
import rtm_carry_online_budget_gate_witness as witness
import torch

REG = "b4169b608b6aef2b9fde7f34b28364b1df22a6e0"
LOCK = "b5714cb52e6a20d519b2b9d62872c226eb7b1d722bdaa1cecd2e6788d2329ba1"
basis = clockfit.basis
fit = clockfit.fit
NAMES = ("neither", "once", "bothOther", "bothWin")


def cells(panel, info, cuts):
    state, q, *_ = fit.ternary.observations(panel, info, cuts)
    common, _, _, group, b, c = panel
    full = clockfit.ElapsedPhaseTrust.state(common)
    assert torch.equal(full, torch.cat((state, state + 12)))
    return full, q.repeat(2, 1, 1), group, b[:, 1:], c[:, 1:, 1:]


def aggregate(parts):
    return [
        torch.stack(v).mean(0)
        for v in zip(*(fit.ternary.compress(t, 24) for t in parts), strict=True)
    ]


def difference(b, c, z):
    gain = ((b - (c @ z[..., None]).squeeze(-1)) * z).sum(-1)
    odds = b[..., 4] - c[..., 4, 4]
    return gain - odds, odds


def classify(training, main, z):
    seen = []
    delta = []
    for b, c in training:
        coverage = c[main].diagonal(dim1=-1, dim2=-2).sum((0, 2))
        assert (coverage >= 0).all()
        seen.append(coverage > 0)
        values, _ = difference(b, c, z)
        delta.append(values[main].mean(0))
    assert len(delta) == 2
    count = torch.stack(seen).long().sum(0)
    accept = (count == 2) & (torch.stack(delta) > 1e-14).all(0)
    return count + accept.long(), torch.stack(delta)


def evaluate(index, arm, panels, expanded, main, old):
    raw = {k: np.array(old["panels"][k]) for k in ("fixed", "odds")}
    raw["previous"] = np.array(old["panels"]["internal"])
    checks = []
    records = {}
    for mode in (*basis.MODES[:6], "off"):
        source = "internal" if mode == "off" else mode
        reads = fit.ternary.signals(
            panels, index, "relationOff" if mode == "off" else mode
        )
        entries = []
        values = []
        for hold, w in enumerate(old["weights"][source]):
            train = [t for t in range(3) if t != hold]
            assert w["train"] == [4 * t + i for t in train for i in range(4)]
            assert w["held"] == list(range(4 * hold, 4 * hold + 4))
            cuts = torch.tensor(w["cuts"], dtype=torch.float64)
            z = (
                torch.tensor(w["logits"], dtype=torch.float64)
                .softmax(-1)[..., 1:]
                .reshape(216, 5)
            )

            def fold(t, reads=reads, cuts=cuts):
                return [
                    cells(expanded[i], reads[i], cuts) for i in range(4 * t, 4 * t + 4)
                ]

            if mode == "off":
                group = torch.tensor(records["internal"][hold]["group"])
                gains = None
            else:
                assert cuts.tolist() == fit.ternary.calibrate(reads, hold).tolist()
                group, gains = classify([aggregate(fold(t)) for t in train], main, z)
            odds = torch.zeros_like(z)
            odds[:, 4] = 1
            revised = torch.where((group == 3)[:, None], z, odds)
            held = fold(hold)
            b, c = aggregate(held)
            delta, base = difference(b, c, z)
            parts = torch.stack([delta[:, group == i].sum(1) for i in range(4)], 1)
            expected = torch.tensor(old["means"][mode], dtype=z.dtype).reshape(3, 24)[
                hold
            ]
            anchor = torch.tensor(old["means"]["odds"], dtype=z.dtype).reshape(3, 24)[
                hold
            ]
            scored = [
                witness.evaluate([v], revised.reshape(24, 9, 5)) * 4 for v in held
            ]
            values.extend(v.numpy() for v in scored)
            checks.extend(
                [
                    float((expected - base.sum(1) - parts.sum(1)).abs().max()),
                    float((anchor - base.sum(1)).abs().max()),
                    float(
                        (anchor + parts[:, 3] - torch.stack(scored).mean(0)).abs().max()
                    ),
                ]
            )
            entries.append(
                {
                    "held": hold,
                    "group": group.tolist(),
                    "training": None if gains is None else gains.tolist(),
                    "contribution": parts.tolist(),
                }
            )
        raw[mode] = np.stack(values)
        records[mode] = entries
        print(arm, mode, file=sys.stderr, flush=True)
    assert max(checks) < 1e-12
    mask = np.tile(main.numpy(), 3)
    stats = fit.previous.summarize(raw, mask)

    def means(mode):
        return np.concatenate([x["contribution"] for x in records[mode]])[mask].mean(0)

    contributions = {k: means(k).tolist() for k in records}
    x = means("internal")
    return {
        **stats,
        "contributions": contributions,
        "cells": records,
        "error": max(checks),
        "bothMajority": bool(x.sum() < -1e-14 and x[2:].sum() <= 0.5 * x.sum()),
        "bothWinLoses": bool(x[3] < -1e-14),
        "panels": {k: v.tolist() for k, v in raw.items()},
    }


@torch.no_grad()
def report(folder):
    src = basis.t.path("5168-gate-transferfit.json")
    audit = basis.t.path("5162-gate-elapsed.json")
    assert basis.t.sha(src) == LOCK and basis.t.sha(audit) == clockfit.LOCK
    ref, meta = [json.loads(p.read_text()) for p in (src, audit)]
    manifest, panels = fit.ternary.load()
    assert (
        ref["keys"]
        == meta["keys"]
        == [f"R{n}/{k}" for n in manifest["series"] for k in manifest["keys"]]
    )
    main = torch.tensor([k.endswith("/all") for k in manifest["keys"]])
    expanded = clockfit.expand(folder, meta["checks"], panels)
    results = {
        arm: evaluate(i, arm, panels, expanded, main, ref["results"][arm])
        for i, arm in enumerate(basis.ARMS)
    }
    for mode in ("direct", "relationOff", "mlp", "untied", "fixed", "odds"):
        np.testing.assert_array_equal(
            results["Qwen4388"]["panels"][mode], results["Gemma4388"]["panels"][mode]
        )
    return {
        "run": 5169,
        "registration": REG,
        "source": LOCK,
        "keys": ref["keys"],
        "groups": NAMES,
        "controls": fit.previous.CONTROLS,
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
