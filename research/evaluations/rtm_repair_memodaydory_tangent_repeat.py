"""Paired confirmation on fresh synthetic draws with all readout coefficients frozen."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_tangent_cross as cross
import torch
from rtm_repair_memodaydory_tangent_exact import exact

REG = "40962a1020b8c11b9784cb18522f60fe306b30db"
SEEDS = (982001, 983001)
BLOCKS = 32
ARMS = (0, 1, 3)
M = 4
META = {
    "registration": REG,
    "prior": cross.PRIOR,
    "paths": [cross.META["paths"][i] for i in ARMS],
    "method": cross.METHODS[M],
    "bases": list(SEEDS),
    "increment": 20,
    "blocks": BLOCKS,
    "pairs": cross.fit.SIZE,
    "rate": cross.RATES[0],
    "test": "two-sided whole-pair sign flip",
    "family": 4,
    "alpha": 0.05,
    "scope": "independent one-token draws from two fixed artificial bases",
}


def replay(params, seed, verify):
    data = cross.capture_case(params, seed, 0, serial=verify)
    bits, exits = data["bits"].numpy(), data["exits"].numpy()
    a = data["a"].numpy()
    if verify and not cross.replay.verify(
        data["base"].numpy(),
        a,
        data["projection"].numpy(),
        params["coef"].numpy(),
        bits,
        exits,
    ):
        raise ArithmeticError("Independent postprocessing replay failed")
    return {
        "bits": bits[list(ARMS), M],
        "exits": exits[list(ARMS), M],
        "allowed": a != 0,
    }


def capture(verify=False):
    params = cross.prereq()
    records = [
        replay(params[j], seed + 20 * i, verify)
        for j, seed in enumerate(SEEDS)
        for i in range(BLOCKS)
    ]
    return {
        k: np.stack([r[k] for r in records]).reshape(2, BLOCKS, *v.shape)
        for k, v in records[0].items()
    }


def check_exact(x):
    # Independent integer counts via one two-point convolution for each nonzero pair.
    info = exact(x)
    mass = Counter({0: 1})
    for d in x[x != 0].tolist():
        new = Counter()
        for val, count in mass.items():
            new[val + d] += count
            new[val - d] += count
        mass = new
    measured = sum(x.tolist())
    numerator = sum(v for k, v in mass.items() if abs(k) >= abs(measured))
    denominator = sum(mass.values())
    low = min(measured - i for i in x.tolist())
    if (numerator, denominator, low, measured) != (
        int(info["numerator"]),
        int(info["denominator"]),
        info["low"],
        info["observed"],
    ):
        raise ArithmeticError("Sign randomization mismatch")
    # Exact integer comparison with Bonferroni threshold 1/80.
    return {**info, "pass": bool(low > 0 and 80 * numerator <= denominator)}


def compare(bits, exits, eligible, truth):
    if (
        bits.ndim != 4
        or bits.shape[1] != 3
        or bits.shape[3] != 2
        or bits.dtype != bool
        or exits.shape != bits.shape
        or exits.dtype != np.int8
        or not np.isin(exits, (42, 46, 51)).all()
        or truth.shape != bits[:, 0].shape
        or truth.dtype != bool
        or eligible.shape != truth.shape
        or eligible.dtype != bool
        or np.any(eligible[..., 0] != eligible[..., 1])
    ):
        raise ValueError("Expected aligned three-way traces")
    if (
        np.any((bits != bits[:, 0:1]) & ~eligible[:, None])
        or np.any((exits != exits[:, 0:1]) & ~eligible[:, None])
        or np.any((exits == 42) & eligible[:, None])
    ):
        raise ValueError("Variation outside intervention support")
    good = bits == truth[:, None]
    totals = good.sum((2, 3))
    work = (exits - 42).sum((2, 3))
    result = []
    for k in (0, 2):
        by_pair = good[:, 1].sum(-1) - good[:, k].sum(-1)
        by_block = totals[:, 1] - totals[:, k]
        detail = check_exact(by_pair.flatten())
        if not np.array_equal(by_pair.sum(1), by_block):
            raise ArithmeticError("Block accounting")
        result.append(
            {
                **detail,
                "control": META["paths"][k],
                "fixed": int((good[:, 1] & ~good[:, k]).sum()),
                "lost": int((~good[:, 1] & good[:, k]).sum()),
                "earlier": int((exits[:, 1] < exits[:, k]).sum()),
                "later": int((exits[:, 1] > exits[:, k]).sum()),
                "blockWTL": [int((np.sign(by_block) == z).sum()) for z in (1, 0, -1)],
            }
        )
    return {
        "eligibleRows": int(eligible.sum()),
        "hits": totals.sum(0).tolist(),
        "both": good.all(-1).sum((0, 2)).tolist(),
        "work": work.sum(0).tolist(),
        "blocks": totals.tolist(),
        "perBlockWork": work.tolist(),
        "comparisons": result,
        "success": all(r["pass"] for r in result),
    }


def score(path, seal):
    raw = io.load(path, seal)
    info = json.loads(path.read_text())
    if any(info.get(k) != v for k, v in META.items()):
        raise ValueError("Protocol change")
    replica = capture(True)
    if raw.keys() != replica.keys() or any(
        raw[k].dtype != v.dtype or not np.array_equal(raw[k], v)
        for k, v in replica.items()
    ):
        raise ArithmeticError("Independent grid replay mismatch")
    bases = []
    for j, seed in enumerate(SEEDS):
        truth = np.stack(
            [
                cross.fit.sample(seed + 20 * i, cross.fit.SIZE, cross.RATES[0])[
                    1
                ].numpy()
                > 0
                for i in range(BLOCKS)
            ]
        )
        bases.append(compare(raw["bits"][j], raw["exits"][j], raw["allowed"][j], truth))
    return {
        "protocol": META,
        "seal": seal,
        "reproduced": True,
        "bases": bases,
        "passed": all(x["success"] for x in bases),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("collect", "score"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--seal")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage == "collect" and not args.seal:
        if args.path.exists() or args.path.with_suffix(".npz").exists():
            raise FileExistsError(args.path)
        args.path.parent.mkdir(parents=True, exist_ok=True)
        io.save(args.path, META, capture())
    elif args.stage == "score" and args.seal:
        print(json.dumps(score(args.path, args.seal), sort_keys=True, allow_nan=False))
    else:
        parser.error("Seal required for scoring only")
