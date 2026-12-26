"""R5168. Fit on two archives with a feasibility solver and test the excluded trial."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_clockbound as bound
import torch

REG = "6cfc2331f9bddc4f5b578cff8db7699c3b4dff0d"
LOCK = "4ae8edb6625744109bdb2699cd200c171442d6c8967f55919422ead0ef1f39a6"
fit = bound.clockfit.fit
basis = fit.basis
witness = bound.pooled.witness


def probabilities(x):
    retain = (1 - x.sum(-1, keepdim=True)).clamp_min(0)
    prob = torch.cat((retain, x), -1) + 1e-12
    return (prob / prob.sum(-1, keepdim=True)).log()


def fit_trial(arm, index, meta, original, expanded, prev, frozen, solutions, stored):
    main = torch.tensor([k.endswith("/all") for k in meta["keys"]])

    def train(data, mask, cls, penalty, mode, train_indices):
        assert cls is bound.clockfit.ElapsedPhaseTrust and torch.equal(main, mask)
        assert len(data) == len(set(train_indices)) == 8
        folds = sorted({i // 4 for i in train_indices})
        assert len(folds) == 2 and train_indices == [
            4 * h + j for h in folds for j in range(4)
        ]
        train_target = torch.cat(
            [witness.targets(original[4 * h : 4 * h + 4], meta["keys"]) for h in folds]
        )
        b, c = [
            torch.stack(v).reshape(2, 4, *v[0].shape).mean(1).flatten(0, 1)
            for v in zip(*data, strict=True)
        ]
        assert b.shape == (48, 216, 5)
        key = "-".join(map(basis.digest, (b, c, train_target)))
        if key not in solutions:
            if stored is None:
                sol = bound.capacity.solve(
                    b.numpy(), c.numpy(), train_target.numpy(), iterations=128
                )
                if sol["status"] == "feasible":
                    # The point suffices to certify a positive margin.
                    del sol["proof"]
            else:
                sol = stored[key]
            assert sol["lower"] is not None
            solutions[key] = sol
        sol = solutions[key]
        print(
            arm,
            mode,
            folds,
            sol["status"],
            len(sol["traceMicro"]),
            file=sys.stderr,
            flush=True,
        )
        point = witness.point(sol["point"], 24, 9)
        logits = probabilities(point)
        assert torch.isfinite(logits).all()
        val = fit.score(b, c, logits) - train_target
        assert abs(float(val.min()) - sol["lower"]) < 1e-12
        return logits, {"solution": key, "margin": float(val.min()), "trained": folds}

    r = fit.evaluate(
        expanded,
        index,
        arm,
        main,
        prev,
        frozen,
        bound.clockfit.ElapsedPhaseTrust,
        unsplit=original,
        trainer=train,
    )
    assert r["checked"] == 72 and max(r["checks"]) < 1e-12
    # Rebuild uncompressed rows after all weights are set. Only here score transfer.
    target = [
        witness.targets(original[4 * h : 4 * h + 4], meta["keys"]) for h in range(3)
    ]
    stats = {}
    for mode in basis.MODES[:6]:
        reads = fit.ternary.signals(original, index, mode)
        rows = []
        for hold, w in enumerate(r["weights"][mode]):
            tr = w["trace"]
            assert tr["trained"] == [i for i in range(3) if i != hold]
            assert w["held"] == list(range(4 * hold, 4 * hold + 4)) and set(
                w["train"]
            ).isdisjoint(w["held"])
            assert w["cuts"] == prev["results"][arm]["weights"][mode][hold]["cuts"]
            sol = solutions[tr["solution"]]
            cuts = fit.ternary.calibrate(reads, hold)
            assert cuts.tolist() == w["cuts"]
            parts = []
            for panel, paired, info in zip(original, expanded, reads, strict=True):
                state, q, *_ = fit.ternary.observations(panel, info, cuts)
                common, _, _, group, b, c = paired
                full = bound.clockfit.ElapsedPhaseTrust.state(common)
                assert torch.equal(full, torch.cat((state, state + 12)))
                parts.append((full, q.repeat(2, 1, 1), group, b[:, 1:], c[:, 1:, 1:]))
            groups = [parts[j : j + 4] for j in (0, 4, 8)]
            tests = [groups[h] for h in tr["trained"]]
            threshold = torch.cat([target[h] for h in tr["trained"]])
            proof_error = None
            if sol["status"] != "unresolved":
                proof_error = bound.pooled.verify(sol, tests, threshold, states=24)
                assert proof_error < 1e-12
            x = witness.point(sol["point"], 24, 9)
            z = torch.tensor(w["logits"], dtype=x.dtype).softmax(-1)[..., 1:]
            exact = torch.stack([witness.evaluate(g, x) for g in groups])
            actual = torch.stack([witness.evaluate(g, z) for g in groups])
            conversion = float((exact - actual).abs().max())
            assert conversion < 1e-12
            expected = torch.tensor(r["means"][mode], dtype=x.dtype).reshape(3, 24)[
                hold
            ]
            runtime_error = float((expected - actual[hold]).abs().max())
            assert runtime_error < 1e-12
            train_gap = actual[tr["trained"]].flatten() - threshold
            assert abs(float(train_gap.min()) - tr["margin"]) < 1e-12
            gap = actual[hold] - target[hold]
            rows.append(
                {
                    "held": hold,
                    "status": sol["status"],
                    "trainMin": float(train_gap.min()),
                    "trainPass": bool(train_gap.min() > 0),
                    "heldMin": float(gap.min()),
                    "heldPass": bool(gap.min() > 0),
                    "heldMiss": int((gap <= 0).sum()),
                    "conversion": conversion,
                    "runtimeError": runtime_error,
                    "proofError": proof_error,
                }
            )
        stats[mode] = rows
    r["transfer"] = stats
    return r


def report(folder, replay):
    source = basis.t.path("5163-gate-clockfit.json")
    cal = basis.t.path("5155-gate-ternary.json")
    base = basis.t.path("5162-gate-elapsed.json")
    assert (
        basis.t.sha(source) == LOCK
        and basis.t.sha(cal) == fit.LOCK
        and basis.t.sha(base) == bound.clockfit.LOCK
    )
    prev, frozen, ref = [json.loads(p.read_text()) for p in (source, cal, base)]
    meta, panels = fit.ternary.load()
    assert (
        prev["keys"]
        == ref["keys"]
        == [f"R{n}/{k}" for n in meta["series"] for k in meta["keys"]]
    )
    expanded = bound.clockfit.expand(folder, ref["checks"], panels)
    stored = None if replay is None else json.loads(replay.read_text())["solutions"]
    solutions = {}
    results = {
        name: fit_trial(
            name, i, meta, panels, expanded, prev, frozen, solutions, stored
        )
        for i, name in enumerate(basis.ARMS)
    }
    for mode in ("direct", "relationOff", "mlp", "untied", "fixed", "odds"):
        np.testing.assert_array_equal(
            results["Qwen4388"]["panels"][mode], results["Gemma4388"]["panels"][mode]
        )
    return {
        "run": 5168,
        "registration": REG,
        "source": LOCK,
        "scipy": bound.capacity.scipy.__version__,
        "keys": ref["keys"],
        "controls": fit.previous.CONTROLS,
        "solutions": solutions,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(report(args.folder, args.replay), sort_keys=True, allow_nan=False))
