"""WEKA. Certifying a skipped observation when one more action remains."""

import json
from fractions import Fraction as F
from itertools import product

import rtm_repair_memodaydory_bobwhite as b

AXES = (-7, -4, -1, 1, 4, 7)
GAINS = ((6, 4, 0, 4), (3, 1, 0, 1), (7, 3, 0, 5))
ACTIONS = (0, 1, 3)


def plan(w, r, j):
    choices = [k for k in ACTIONS if k != j]
    t = b.moment(w)
    by = {k: sum(b.hit(b.read(w, r, k, v)) for v in b.SIG) for k in choices}
    best = max(choices, key=by.__getitem__)
    exact = {
        k: max(
            abs(8 * t),
            abs(r[k] * sum(u * h[k] * h[3] for u, h in zip(w, b.LATENT, strict=True))),
        )
        for k in choices
    }
    assert best == max(choices, key=exact.__getitem__)
    children = [b.read(w, r, best, s) for s in b.SIG]
    val = tuple(F(b.moment(v), sum(v)) for v in children)
    return (t > 0, best, *[v > 0 for v in val]), val, by[best]


def record(i, x, y, r, j):
    w = b.prior(i, x, y)
    direct, _, s0 = plan(w, r, j)
    both = [plan(b.read(w, r, j, v), r, j) for v in b.SIG]
    steps = [row[0] for row in both]
    loss = F(sum(row[2] for row in both) - 16 * s0, sum(w) * 256)
    strong = abs(8 * b.moment(w)) > abs(
        r[j] * sum(u * h[3] * h[j] for u, h in zip(w, b.LATENT, strict=True))
    )
    sign = all(t[0] == direct[0] for t in steps)
    action = all(t[:2] == direct[:2] for t in steps)
    safe = all(t == direct for t in steps)
    assert loss >= 0 and (not safe or loss == 0) and (not strong or sign)
    return {
        "strict": strong,
        "sign": sign,
        "action": action,
        "safe": safe,
        "loss": loss,
        "direct": direct,
        "steps": steps,
    }


def study():
    data = []
    for i, x, y, r, j in product(range(1, 8), AXES, AXES, GAINS, ACTIONS):
        data.append(((i, x, y, r, j), record(i, x, y, r, j)))
    result = {"count": len(data)}
    for col in ("strict", "sign", "action", "safe"):
        chosen = [(k, q) for k, q in data if q[col]]
        worst = max(chosen, key=lambda item: item[1]["loss"])
        result[col] = {
            "n": len(chosen),
            "bad_action": sum(not q["action"] for _, q in chosen),
            "bad_final_only": sum(q["action"] and not q["safe"] for _, q in chosen),
            "losses": sum(q["loss"] > 0 for _, q in chosen),
            "loss": str(sum(q["loss"] for _, q in chosen) / len(chosen)),
            "worst": [worst[0], str(worst[1]["loss"])],
        }
    result["examples"] = []
    for r, j in ((GAINS[0], 1), (GAINS[1], 3)):
        q = record(4, -4, 7, r, j)
        result["examples"].append({**q, "loss": str(q["loss"])})
    return result


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
