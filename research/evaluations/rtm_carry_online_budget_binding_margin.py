"""R5279. Calibrate a rare-error repair rule on clean R5124 rows only."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_binding_context as ctx
import rtm_carry_online_budget_binding_transfer as transfer
import torch

from research.runtime.rtm_binding_margin import calibrate, decide

REG = "1de7a6883780555adfc70d6bc3e95e9ed5115ffb"
FIELDS = ("falseRepair", "correctRepair", "netOne", "netTen")


def scores(base, rows, signals):
    out = {k: [base[k](rows)] for k in ("conditional", "discriminative")}
    off = base["off"](rows, rows.new_zeros((*rows.shape[:2], 2)))
    torch.testing.assert_close(off, out["conditional"][0], atol=1e-12, rtol=1e-12)
    out["off"] = [off]
    for j, arm in enumerate(ctx.ARMS):
        for m, name in enumerate(ctx.run.KINDS):
            key = arm + "/" + name
            out[key] = [
                model(rows, signals[:, j, k, m]) for k, model in enumerate(base[key])
            ]
    return out


def measure(z, threshold):
    if threshold is None:
        _, false, correct, _ = ctx.measures(z).T
    else:
        picks = [decide(z.roll(-r, 0), threshold) for r in range(3)]
        false = (picks[0] != 0).double().numpy()
        correct = ((picks[1] == 2).double() + (picks[2] == 1).double()).numpy() / 2
    return np.stack(
        [false, correct, 0.01 * correct - 0.99 * false, 0.1 * correct - 0.9 * false],
        axis=-1,
    )


def thresholds(base):
    parts = []
    clean = set()
    with np.load(ctx.run.PATH) as reads:
        for i in range(4):
            ctx.run.check(i, reads)
            x = torch.from_numpy(reads[f"writes{i}"])
            clean.update(row.tobytes() for row in x[0].numpy())
            parts.append(scores(base, x, torch.from_numpy(reads[f"panel{i}"])))
    cuts = {}
    for name in parts[0]:
        cuts[name] = []
        for block in zip(*(p[name] for p in parts), strict=True):
            z = torch.cat(block, dim=1)
            cut = calibrate(z)
            assert decide(z, cut).count_nonzero() <= z.shape[1] // 1000
            cuts[name].append(cut)
    return cuts, clean, z.shape[1]


def assess(results, arm):
    wins = []
    key = arm + "/internal"
    for k, row in results.items():
        if k.startswith("pooled/") or not k.endswith("/initial"):
            continue
        ref = max(
            row[name]["netOne"]
            for name in (
                "conditional",
                "off",
                "directClass",
                "Qwen4388/direct",
                "Qwen4476/direct",
                key + "/old",
            )
        )
        d = row[key]
        if (
            d["netOne"] > max(0.0, ref) + 1e-12
            and d["correctRepair"] >= 0.20 - 1e-12
            and d["falseRepair"] <= 0.001 + 1e-12
        ):
            wins.append(k)
    return {"won": wins, "pass": len(wins) == 4}


@torch.no_grad()
def report():
    x, signals, hashes, _ = ctx.train_rows()
    base = ctx.fit(x, signals, True)
    cuts, clean, count = thresholds(base)
    seen = {row.tobytes() for row in x.numpy()}
    panels = []
    inputs = []
    with np.load(transfer.QWEN) as reads:
        for i in range(4):
            signals = torch.from_numpy(transfer.validate_qwen(i, reads))
            rows = torch.from_numpy(reads[f"writes{i}"])
            assert all(
                row.tobytes() not in clean and row.tobytes() not in seen
                for row in rows[0].numpy()
            )
            block = scores(base, rows, signals)
            terms = {}
            for name, group in block.items():
                terms["directClass" if name == "discriminative" else name] = np.mean(
                    [measure(z, c) for z, c in zip(group, cuts[name], strict=True)],
                    axis=0,
                )
                if name != "discriminative":
                    terms[name + "/old"] = np.mean(
                        [measure(z, None) for z in group], axis=0
                    )
            np.testing.assert_array_equal(terms["off"], terms["conditional"])
            with patch.object(ctx.run.pred, "output", transfer.pred.output):
                panels.append(ctx.aggregate(ctx.routing(i), terms))
            inputs.append(transfer.pred.sha(transfer.pred.output(i)))
    with patch.object(ctx, "METRICS", FIELDS):
        results = ctx.pool(panels)
    return {
        "run": 5279,
        "registration": REG,
        "exploratory": True,
        "training": hashes,
        "calibration": ctx.run.pred.sha(ctx.run.PATH),
        "n": count,
        "unique": len(clean),
        "thresholds": cuts,
        "inputs": inputs,
        "reads": transfer.pred.sha(transfer.QWEN),
        "panels": panels,
        "results": results,
        "decisions": {arm: assess(results, arm) for arm in ctx.ARMS},
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
