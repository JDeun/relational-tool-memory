"""KIWI. Contrast rounding in an ordinary vector with rounding in recurrent storage."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_almond as a
import rtm_repair_memodaydory_fig as f
import torch

DT = f.DT
TYPES = {"fp64": DT, "fp32": torch.float32, "bf16": torch.bfloat16}
KEYS = ("original", "corrected")


def pick(prob):
    ok = prob >= prob.amax(-1, keepdim=True) - 1e-10
    return ok.long().argmax(-1)


def policy(m):
    """No archived controls or truth labels enter this terminal predictor."""
    x, y = torch.tensor(a.PAIRS, dtype=DT).T
    u = torch.tensor(a.HIST, dtype=DT)[:, 0]
    front = torch.tensor(
        [[a.front(h, *xy) for xy in a.PAIRS] for h in a.HIST], dtype=DT
    )
    p = (front / front.sum(-1, keepdim=True))[None].expand(len(m), -1, -1)
    ans = [pick(p)]
    gains = [p.amax(-1)]
    q, b, c0, c1 = m[:, None, None, :].unbind(-1)
    t = x + (y - x) * q
    e = u[:, None] * x
    for v in (t, t - 2 * (c0 * x + c1 * y)):
        pos = p * ((16 + 5 * t + 2 * b + 6 * e * v) / 32)
        neg = p - pos
        for part in (neg, pos):
            ans.append(pick(part / part.sum(-1, keepdim=True)))
        gains.append(neg.amax(-1) + pos.amax(-1) - 1 / 64)
    action = torch.tensor(a.ACTIONS)[pick(torch.stack(gains, -1))]
    return torch.stack([action, *ans], -1)


def measure(recovered, m, truth):
    error = (recovered - m).abs()
    compare = policy(recovered) != truth
    return {
        "rows": len(m),
        "max": error.max().item(),
        "mae": error.mean().item(),
        "action": int(compare[:, :, 0].sum()),
        "answer": int(compare[:, :, 1:].any(-1).sum()),
        "any": int(compare.any(-1).sum()),
    }


@torch.no_grad()
def audit(data):
    moments = torch.cat([f.pack(data, key) for key in KEYS])
    truth = torch.tensor([row[key]["policy"] for key in KEYS for row in data])
    n = len(data)
    changed = truth[n:] != truth[:n]
    tokens = torch.full((2 * n, 1), 5, dtype=torch.long)
    scores = []
    for seed in f.SEEDS:
        stack = f.s.a.t.make(seed)
        for site in f.SITES:
            base, op = f.s.base(stack, site)
            basis = f.axes(op)
            for mode in (*f.MODES, "separate"):
                separate = mode == "separate"
                if separate:
                    actual = repeat = moments
                else:
                    states = []
                    # Original, correction, undo and redo each start from the same prefix.
                    for payload in (moments[:n], moments[n:], moments[:n], moments[n:]):
                        change = f.encode(base, basis, payload, mode)
                        states.append(f.s.trace(stack, site, tokens[:n], change)[0])
                    actual, repeat = torch.cat(states[:2]), torch.cat(states[2:])
                for precision, t in TYPES.items():
                    stored = actual.to(t).to(DT)
                    if not torch.equal(stored, repeat.to(t).to(DT)):
                        raise ArithmeticError("replay mismatch")
                    rec = f.valid(stored) if separate else f.decode(stored, basis, mode)
                    metrics = measure(rec, moments, truth)
                    policy_rows = policy(rec)
                    metrics["corrected_changes"] = int(
                        (policy_rows[n:] != policy_rows[:n]).any(-1).sum()
                    )
                    scores.append(
                        {
                            "seed": seed,
                            "site": site,
                            "mode": mode,
                            "precision": precision,
                            **metrics,
                        }
                    )
    return {
        "exact_changes": int(changed.any(-1).sum()),
        "exact_action_changes": int(changed[:, :, 0].sum()),
        "reference": measure(moments, moments, truth),
        "restored": True,
        "scores": scores,
    }


if __name__ == "__main__":
    f.s.a.t.setup()
    print(
        json.dumps(
            audit(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            allow_nan=False,
        )
    )
