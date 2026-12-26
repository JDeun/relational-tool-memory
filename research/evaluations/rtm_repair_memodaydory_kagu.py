"""KAGU. Recover signs and normalized predictions after revising an earlier event."""

import json
import math

import rtm_repair_memodaydory_hornbill as h
import torch

a, b, t, g, DT = h.a, h.b, h.t, h.g, h.DT
SEEDS = range(1877101, 1877105)
EDIT = 11


def stress(data, theta):
    # Generator only. Force the independent channel to disagree with the reliable
    # one after the edit. The learner receives only the resulting report tokens.
    prev = b.prior_labels(data)
    pair = b.reports(data.words)
    select = theta * prev > 0
    reliable = torch.where(select, pair[:, :, 0], pair[:, :, 1])
    left = torch.where(select, reliable, -reliable)
    words = data.words.clone()
    words[:, EDIT + 3 :] = 12 + 1 + (left[:, EDIT + 1 :] > 0).long()
    return b.History(words, data.truth)


def energy(net, row, z):
    rawq = torch.cat((z, torch.ones_like(z[:, :1])), 1)
    q = g.s.unit(rawq)
    other0 = (q * row.state[:, 0, :, 1]).sum(1, keepdim=True)
    other1 = (row.origin[:, 1, :, None] * row.state[:, 1]).sum(1)
    other = torch.cat((other0, other1), 1) * row.gate[:, 1:4] / math.sqrt(3)
    den = other.square().sum(1) + 4 * net.c["rms_norm_eps"]
    scale = row.gate[:, 0].square() / (3 * (rawq.square().sum(-1) + 1e-6))
    return den / scale


def recover(score, num):
    # A zero numerator leaves no information about the other columns.
    if (score == 0).any():
        raise ValueError("cannot recover from a zero score")
    return ((2 / score).square() - 1) * num.square()


def normalized(x, k):
    return 2 * x / (x.square() + k).sqrt()


def simulate(code, m, k=None):
    out = []
    for i, z in enumerate(code.unbind(1)):
        x = h.reduced(z, m)
        v = x if k is None else normalized(x, k[:, i])
        m = b.choose(v)
        out.append(v)
    return torch.stack(out, 1)


def assess(x, ref):
    if not torch.isfinite(x).all():
        raise ArithmeticError("nonfinite recovery")
    err = (x - ref).abs()
    return {
        "maximum": float(err.max()),
        "above_tolerance": int((err > 1e-8).sum()),
        "different": int((b.choose(x) != b.choose(ref)).sum()),
    }


def revise(stack, weight, words):
    tape = h.capture(stack, words)
    edits = torch.ones((len(words), h.T), dtype=DT)
    edits[:, EDIT] = -1
    old = h.replay(stack, tape.rows, words, weight, "input", edits=edits)
    emb = stack.ctx.net.w["model.embed_tokens.weight"]
    z = emb[words[:, EDIT + 2 :]] @ weight
    k = torch.stack(
        [energy(stack.nets[1], row, z[:, i]) for i, row in enumerate(tape.rows[EDIT:])],
        1,
    )
    before = b.choose(old[:, EDIT - 1 : -1])
    num = z[:, :, 0] + before * z[:, :, 1]
    prev = before[:, 0]
    inverse = recover(old[:, EDIT:], num)
    predicted = {
        "scalar": simulate(z, prev, k),
        "rounded": simulate(z, prev, k.bfloat16().to(DT)),
        "inverse": simulate(z, prev, inverse),
        "sign": simulate(z, prev),
    }
    ref = h.replay(stack, tape.rows, words, weight, "input")[:, EDIT:]
    changed = b.choose(old[:, EDIT:]) != b.choose(ref)
    return (
        old[:, EDIT:],
        ref,
        {
            "count": len(words),
            "changes": int(changed.sum()),
            "last_changes": int(changed[:, -1].sum()),
            "min_abs_score": float(old[:, EDIT:].abs().min()),
            "min_abs_num": float(num.abs().min()),
            "scalar_count": k.size(1),
            "diagnostics": {
                name: assess(x, ref) for name, x in predicted.items() if name != "sign"
            },
            "sign_mismatch": int((b.choose(predicted["sign"]) != b.choose(ref)).sum()),
        },
    )


def run(seed):
    theta = 1 if seed % 2 else -1
    stack = t.make(seed)
    weight = h.train(stack, h.draw(seed + 20, theta, 160, 16))["input"]
    results = {}
    for key, offset in (("ordinary", 40), ("stress", 60)):
        test = h.draw(seed + offset, theta, 256, 24)
        if key == "stress":
            test = stress(test, theta)
        old, ref, row = revise(stack, weight, test.words)
        target = test.truth[:, EDIT:]
        start = b.choose(old) == target
        end = b.choose(ref) == target
        results[key] = {
            **row,
            "fixed": int((end & ~start).sum()),
            "lost": int((~end & start).sum()),
            "last_fixed": int((end[:, -1] & ~start[:, -1]).sum()),
            "last_lost": int((~end[:, -1] & start[:, -1]).sum()),
        }
    return results


def summary(rows):
    out = {
        j: sum(row[j] for row in rows)
        for j in (
            "count",
            "changes",
            "last_changes",
            "fixed",
            "lost",
            "last_fixed",
            "last_lost",
            "sign_mismatch",
        )
    }
    for name in rows[0]["diagnostics"]:
        d = [row["diagnostics"][name] for row in rows]
        out[name] = {
            "maximum": max(z["maximum"] for z in d),
            **{k: sum(z[k] for z in d) for k in ("above_tolerance", "different")},
        }
    return out


if __name__ == "__main__":
    t.setup()
    rows = [run(s) for s in SEEDS]
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": {key: summary([v[key] for v in rows]) for key in rows[0]},
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
