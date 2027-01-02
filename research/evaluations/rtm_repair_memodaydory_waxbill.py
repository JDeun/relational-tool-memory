"""WAXBILL. Necessary conditions for retaining a bit in a finite precision cache."""

import json
from collections import Counter
from fractions import Fraction

import rtm_repair_memodaydory_kittiwake as k
import torch

SEEDS = range(1857101, 1857109)
LAGS = (3, 6, 9, 12, 16, 24, 32)
EPS = {"zero": 0.0, **{str(p): 2.0**-p for p in (40, 24, 16, 8)}}
TYPES = {
    "fp64": torch.float64,
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def bounded(a, b, radius):
    """Coordinate-wise distance test. Resolve rounded boundary differences exactly."""
    if radius < 0 or not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("invalid states or perturbations")
    if radius == 0:
        return a == b
    distance = (a - b).abs()
    result = distance <= radius
    for ix in (distance == radius).nonzero().tolist():
        j = tuple(ix)
        result[j] = abs(Fraction(float(a[j])) - Fraction(float(b[j]))) <= Fraction(
            radius
        )
    return result


def diagnose(state):
    a, b = state[::2], state[1::2]
    if len(a) != len(b):
        raise ValueError("expected pairs")
    out = {}
    for label, eps in EPS.items():
        mask = bounded(a, b, 2 * eps).flatten(2).all(-1)
        out[label] = {
            "pairs": len(a),
            "overlap": int(mask.all(-1).sum()),
            "heads": mask.sum(0).tolist(),
        }
    return out


def classify(rows):
    n = sum(d["pairs"] for d in rows)
    shared = sum(d["overlap"] for d in rows)
    if not n or not 0 <= shared <= n:
        raise ValueError("invalid population")
    return {
        "pairs": n,
        "overlap": shared,
        "max_hits": 2 * n - shared,
        "max_both": n - shared,
        "heads": [sum(col) for col in zip(*(d["heads"] for d in rows), strict=True)],
    }


def ids(seed):
    rng = torch.Generator().manual_seed(seed + 700)
    first = torch.arange(16, 32).repeat_interleave(16)
    rest = torch.randint(12, (len(first), max(LAGS)), generator=rng)
    return torch.cat(
        (
            first.repeat_interleave(2)[:, None],
            torch.tensor([13, 14]).repeat(len(first), 1).reshape(-1, 1),
            rest.repeat_interleave(2, 0),
        ),
        1,
    )


def evaluate(seed):
    stack = k.t.make(seed)
    words = ids(seed)
    net = stack.nets[0]
    embed = net.w["model.embed_tokens.weight"]
    count = Counter()
    # Fixed original prefix is shared. Round storage at its boundary and
    # after each subsequent token. Arithmetic and convolution stay in FP64.
    path = {}
    start = k.t.expand(stack.prev[0], len(words))
    for key, dtype in TYPES.items():
        path[key] = start._replace(state=start.state.to(dtype).to(k.DT))
    report = {}
    for pos, token in enumerate(words.T):
        for key, dtype in TYPES.items():
            cur, _, _ = k.g.project(net, path[key], embed[token], count)
            path[key] = cur._replace(state=cur.state.to(dtype).to(k.DT))
        if pos - 1 not in LAGS:
            continue
        base = path["fp64"]
        if any(
            not torch.equal(cur.tail, base.tail) for cur in path.values()
        ) or not torch.equal(base.tail[::2], base.tail[1::2]):
            raise ArithmeticError("information still present in convolution history")
        result = {}
        for key, dtype in TYPES.items():
            result[key] = {
                "last": diagnose(base.state.to(dtype).to(k.DT)),
                "every": diagnose(path[key].state),
            }
        if result["fp64"]["last"] != result["fp64"]["every"]:
            raise ArithmeticError("reference paths disagree")
        report[str(pos - 1)] = result
    return report


def summary(rows):
    return {
        str(i): {
            key: {
                mode: {
                    label: classify([r[str(i)][key][mode][label] for r in rows])
                    for label in EPS
                }
                for mode in ("last", "every")
            }
            for key in TYPES
        }
        for i in LAGS
    }


if __name__ == "__main__":
    k.t.setup()
    with torch.no_grad():
        cases = {str(seed): evaluate(seed) for seed in SEEDS}
        print(
            json.dumps(
                {"eps": EPS, "cases": cases, "summary": summary(cases.values())},
                sort_keys=True,
                allow_nan=False,
            )
        )
