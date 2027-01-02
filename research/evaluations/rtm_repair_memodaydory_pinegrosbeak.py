"""PINEGROSBEAK. Distinguish average branch work, launch tails and peak scratch."""

import json
import math

import rtm_repair_memodaydory_owletnightjar as o


def row(p, h, width):
    costs = []
    for a in range(17):
        if width:
            work = 1 + a * 9 / 8 + h * math.ceil(a / width)
        else:
            work = 1 + (16 + h) * (a > 0)
        costs.append(work)
    mean = math.fsum(x * v for x, v in zip(costs, p, strict=True))
    return {
        "mean": mean,
        "p95": costs[o.q95(p)],
        "remaining": 16 + h - mean,
        "peak": (256 * width + 32 if width else 4096),
    }


def study():
    out = {}
    for key, q in o.study().items():
        p = q["live"]["pmf"]
        out[key] = {
            str(h): {
                "base": {"mean": 16 + h, "p95": 16 + h, "remaining": 0, "peak": 4096},
                **{str(width): row(p, h, width) for width in (0, 4, 8, 16)},
            }
            for h in (0, 0.5, 2)
        }
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
