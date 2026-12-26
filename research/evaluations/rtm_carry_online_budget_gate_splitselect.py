"""R5173. Separate validation of revision amount from approval of an override."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_override as prev
import torch

REG = "4411f8ed17532981ee929e51152df6f1c5d6d597"
LOCK = "6d4533790adc4b71b07ece09f01221b39fac58060d34e63dcd1768ba6263a781"
cross = prev.cross
basis = prev.basis
fraction = prev.fraction
NAMES = ("parent", "detail", "reuse", "separate")


def select(training, validation, j, main):
    parent = prev.learn(training, validation[j], main, True)
    detail = prev.learn(training, validation[j], main, False)
    rules = {"parent": parent, "detail": detail}
    rec = {"weights": {k: [x.tolist(), y.tolist()] for k, (x, y) in rules.items()}}
    for name, index in [("reuse", j), ("separate", 1 - j)]:
        delta = []
        for b, c in validation[index]:
            gains = [
                cross.support.difference(b, c, prev.table(*params))[0][main].mean(0)
                for params in (parent, detail)
            ]
            delta.append(gains[1] - gains[0])
        mask = (torch.stack(delta) > prev.TOL).all(0)
        rules[name] = tuple(
            torch.where(mask, x, y) for x, y in zip(detail, parent, strict=True)
        )
        rec[name] = mask.nonzero().flatten().tolist()
    return rules, rec


def policy(panels, expanded, main, a, mode, i, ref, bank):
    source = "internal" if mode == "off" else mode
    entry = ref["records"][source][i]
    train, valid, test = cross.split(*divmod(i, 2))
    assert (
        entry["train"] == train
        and entry["validation"] == valid
        and entry["test"] == test
    )
    parts = [[g[j] for g in valid] for j in (0, 1)]
    flat = [x for g in train for x in g]
    assert len(set(flat + parts[0] + parts[1] + test)) == 12
    if mode == "off":
        cuts, pair = bank[i]
    else:
        cuts = cross.pooled.calibration(cross.read(panels, flat, a, mode))
        assert cuts.tolist() == entry["cuts"]

        def collect(groups):
            return [
                cross.support.aggregate(cross.rows(panels, expanded, g, a, mode, cuts))
                for g in groups
            ]

        training = collect(train)
        validation = [collect([[x] for x in part]) for part in parts]
        pair = [select(training, validation, j, main) for j in (0, 1)]
        if mode == "internal":
            bank[i] = cuts, pair
        if mode == "relationOff":
            assert all(not rec[k] for _, rec in pair for k in NAMES[2:])
    held = cross.rows(panels, expanded, test, a, mode, cuts)
    turns = []
    both = []
    for j, (rules, rec) in enumerate(pair):
        scores, error = prev.evaluate(held, rules)
        action, t = rules["separate"]
        logits = (
            t.new_full((216, 6), -1000.0)
            .scatter_(1, action[:, None], 0.0)
            .reshape(24, 9, 6)
        )
        raw = torch.stack(
            [
                fraction.runtime.score(expanded[h], a, mode, logits, cuts, t)
                for h in test
            ]
        )
        check = float((raw - scores["separate"]).abs().max())
        assert check < 1e-12
        turns.append(
            {
                **(rec if mode != "off" else {"source": source}),
                "calibration": parts[j],
                "approval": parts[1 - j],
                "error": error,
                "runtimeError": check,
                "scores": {k: v.tolist() for k, v in scores.items()},
                "contribution": {
                    k: float((scores[k] - scores["parent"])[:, main].mean())
                    for k in NAMES[2:]
                },
            }
        )
        both.append(scores)
    return {
        "train": train,
        "test": test,
        "turns": turns,
        "scores": {k: ((both[0][k] + both[1][k]) / 2).tolist() for k in NAMES},
    }


@torch.no_grad()
def report(folder):
    p = basis.t.path("5170-gate-crossfit.json")
    prev = basis.t.path("5172-gate-override.json")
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
            stats["separate"]["means"]["relationOff"], common, rtol=0, atol=1e-12
        )
        results[arm] = {"records": records, **stats}
    for name in NAMES:
        for mode in ("direct", "relationOff", "mlp", "untied"):
            np.testing.assert_array_equal(
                results["Qwen4388"][name]["means"][mode],
                results["Gemma4388"][name]["means"][mode],
            )
    return {
        "run": 5173,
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
