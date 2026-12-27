"""SEAHORSE. Quantize the two signals at either side of the output projection."""

import json
from collections import Counter

import rtm_repair_memodaydory_yellowfin as y
import torch

g, o, m, a, DT = y.g, y.o, y.m, y.a, y.DT
BASE = tuple(2309001 + 100 * j for j in range(4))
TYPES = {
    "fp64": DT,
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def audit(bases):
    records = []
    flat = []
    for b in bases:
        flat.extend([b, b + 1])
        env = []
        for k in range(10):
            i = b + 4 + 4 * k
            row = {"wire": i, "past": i + 1, "test": i + 2}
            if k < 6:
                row["feedback"] = i + 3
            env.append(row)
            flat.extend(row.values())
        records.append({"net": b, "init": b + 1, "environments": env})
    if len(set(flat)) != len(flat) or not all(2309001 <= s < 2310000 for s in flat):
        raise ValueError("invalid seed")
    return records


def clean(rows):
    ready = []
    for row in rows:
        if "feedback" in row:
            raise ValueError("test only")
        h = g.wire(row["wire"])
        old = y.sw.draw(row["past"], 12, h, True)
        current, q, b = y.sw.draw(row["test"], 128, h)
        mu, _ = y.infer(y.total(old), current)
        x = torch.nn.functional.normalize(q, dim=-1)
        ready.append(a.Example(mu, x, g.signed((b[:, None] * x).sum(-1))))
    return a.Example(*(torch.cat(t) for t in zip(*ready, strict=True)))


def difference(u, v, dtype):
    return u.to(dtype).to(DT) - v.to(dtype).to(DT)


def forward(stack, theta, reader, d):
    net = stack.nets[2]
    lo, mid, hi = (o.t.expand(c, len(d.mu)) for c in stack.prev)
    column = m.column(theta, "two", d.mu)
    steps = []
    for x in d.questions.unbind(1):
        lo, mid, h = a.lower(stack, lo, mid, x)
        step = o.project(net, hi, h)
        hi = step.cache
        raw = o.b.raw(step, hi)
        gate = step.gate[:, 0]
        score = (m.query(x) * column).sum(1)
        changed = o.b.raw(step, m.patch(step, raw[:, 0, 0] + torch.sign(gate) * score))
        hidden = []
        norm = []
        for r in (raw, changed):
            grouped = (step.gate * r.flatten(1)).reshape(
                len(h), net.c["linear_num_key_heads"], -1
            )
            norm.append(net.norm(grouped)[:, 0, 0])
            hidden.append(o.g.post(net, 4, h, step.gate, r, Counter()))
        row = {"scalar": score, "gate": gate}
        for name, dtype in TYPES.items():
            row["early_" + name] = difference(norm[1], norm[0], dtype)
            row["late_" + name] = difference(hidden[1], hidden[0], dtype) @ reader
        steps.append(row)
    return {k: torch.stack([step[k] for step in steps], 1) for k in steps[0]}


def grade(scores, d):
    gate = scores["gate"].abs()
    reference = scores["scalar"]
    bins = {
        "below_.01": gate < 0.01,
        ".01_to_.1": (gate >= 0.01) & (gate < 0.1),
        "above": gate >= 0.1,
    }
    report = {}
    for name, v in scores.items():
        if name == "gate":
            continue
        if not torch.isfinite(v).all():
            raise ArithmeticError("nonfinite read")
        diff = torch.sign(v) != torch.sign(reference)
        loss = (v == 0) & (reference != 0)
        flip = v * reference < 0
        rec = g.grade(g.signed(v), d.y, g.signed(reference))
        rec.update(
            {
                "lost_sign": int(loss.sum()),
                "reversed": int(flip.sum()),
                **{label: int((mask & diff).sum()) for label, mask in bins.items()},
            }
        )
        report[name] = rec
    return report, {k: int(v.sum()) for k, v in bins.items()}


def run(seeds):
    stack = o.t.make(seeds["net"])
    env = seeds["environments"]
    train, valid = y.combine(env[:4], 256), y.combine(env[4:6], 128)
    init = 0.05 * torch.randn(
        2, dtype=DT, generator=torch.Generator().manual_seed(seeds["init"])
    )
    theta, meta = m.train(
        stack, init, "output", train, valid, m.prep(stack, train), m.prep(stack, valid)
    )
    v, info = y.read_vector(stack)
    d = clean(env[6:])
    scores = forward(stack, theta, v, d)
    literal = y.branch(stack, v, theta, d.mu, d.questions, "native")[0]
    if not torch.equal(literal, scores["late_fp64"]):
        raise ArithmeticError("native read")
    report, bins = grade(scores, d)
    return {
        "seeds": seeds,
        "fit": meta,
        "diagnostics": info,
        "arms": report,
        "bins": bins,
    }


def result(rows):
    total = g.summary([row["arms"] for row in rows], "scalar")
    counts = {k: sum(r["bins"][k] for r in rows) for k in rows[0]["bins"]}
    return {
        "rows": rows,
        "total": total,
        "bins": counts,
        "note": "Fixed and lost favor each row vs scalar. Gaps favor scalar. A lost sign is an exact zero, not necessarily a different decision. Final zero predicts positive. Gate intervals are [0,.01), [.01,.1), [.1,infinity). Only the two stored readouts change precision.",
    }


if __name__ == "__main__":
    table = audit(BASE)
    o.t.setup()
    print(
        json.dumps(result([run(row) for row in table]), sort_keys=True, allow_nan=False)
    )
