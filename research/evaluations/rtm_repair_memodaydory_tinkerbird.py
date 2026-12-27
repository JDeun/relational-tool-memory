"""TINKERBIRD. Compute a byte of first-report answers with selective branching."""

import json

import rtm_repair_memodaydory_nighthawk as n
import torch
from torch.nn import functional as F

SEEDS = range(33101001, 33101009)
EPS = 1e-12


def fit(gen, data, y, g):
    xs, ys = gen
    anchor = (xs * (ys.double() * 2 - 1)[:, None]).mean(0)
    weight = torch.nn.Parameter(torch.zeros_like(anchor))
    opt = torch.optim.Adam([weight], lr=0.08, foreach=False)
    paths, gates, _ = n.encode(data)
    p = n.belief(data.history, data.law, data.copies).repeat_interleave(2, 0)
    for _ in range(4):
        for a, b in zip(
            torch.randperm(len(xs), generator=g).split(256),
            torch.randperm(len(p), generator=g).split(256),
            strict=True,
        ):
            plain = (2 * (xs[a] @ anchor)).sigmoid()
            prob = (p[b] * n.terms(paths[b], gates[b], (anchor, weight))).sum(1)
            loss = (
                F.binary_cross_entropy(
                    prob.clamp(1e-14, 1 - 1e-14), y.flatten()[b].double()
                )
                + F.binary_cross_entropy(plain, ys[a].double())
            ) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
    return anchor, weight.detach()


def beliefs(d):
    rows = []
    for a in range(8):
        hist = d.history.clone()
        hist[:, 0, 1] = a
        rows.append(n.belief(hist, d.law, d.copies))
    return torch.stack(rows, 1).repeat_interleave(2, 0)


def bitpack(x):
    return (x.long() << n.REL).sum(1).to(torch.uint8)


def bitread(code, idx):
    return ((code.long() >> idx) & 1).bool()


def lookup(data, model, indices, branch):
    u, v = model
    z = data.tables[indices, 0, data.start[indices] ^ branch]
    k = data.tables[indices, 1, z]
    y = data.tables[indices, 2, k]
    x = data.commands[indices, y]
    return (2 * (x * (u + n.signbit(z)[:, None] * v)).sum(-1)).sigmoid()


def select(data, model, probs, fixed=False):
    nrow, width, nbranch = probs.shape
    partial = torch.zeros((nrow, width), dtype=n.D)
    remain = torch.ones_like(partial)
    open_items = torch.ones_like(partial, dtype=torch.bool)
    unseen = torch.ones((nrow, nbranch), dtype=torch.bool)
    result = torch.zeros_like(open_items)
    stored = torch.zeros_like(unseen, dtype=n.D)
    comparisons = 0
    for step in range(nbranch):
        ids = torch.where(open_items.any(1))[0]
        if not len(ids):
            break
        mass = probs[ids]
        active = open_items[ids]
        if fixed:
            r = torch.full_like(ids, step)
        else:
            order = (mass * active[:, :, None]).sum(1)
            r = order.masked_fill(~unseen[ids], -1).argmax(1)
            comparisons += len(ids) * (nbranch - 1)
        assert unseen[ids, r].all()
        point = lookup(data, model, ids, r)
        stored[ids, r] = point
        unseen[ids, r] = False
        weights = mass.gather(2, r[:, None, None].expand(-1, width, 1))[:, :, 0]
        remain[ids] -= weights
        partial[ids] += weights * (2 * point - 1)[:, None]
        done = active & (partial[ids].abs() > remain[ids] + EPS)
        result[ids] = torch.where(done, partial[ids] > 0, result[ids])
        open_items[ids] = active & ~done
    if open_items.any():
        ids = torch.where(open_items.any(1))[0]
        assert not unseen[ids].any()
        exact = (probs[ids] * stored[ids, None, :]).sum(2) > 0.5
        result[ids] = torch.where(open_items[ids], exact, result[ids])
    return result, (~unseen).sum(1), int(open_items.sum()), comparisons


def summarize(stats):
    counts, near, ops = stats
    return {
        "lookups": int(counts.sum()),
        "hist": torch.bincount(counts, minlength=9).tolist(),
        "boundary": near,
        "order_comparisons": ops,
    }


def assess(data, y, model):
    p = beliefs(data)
    ids = torch.arange(len(p))
    target = data.history[:, 0, 1].repeat_interleave(2)
    allbits, *chosen = select(data, model, p)
    fixed, *natural = select(data, model, p, True)
    single, *single_stats = select(data, model, p[ids, target, None, :])
    assert torch.equal(fixed, allbits)
    assert torch.equal(single[:, 0], allbits[ids, target])
    byte = bitpack(allbits)
    truth = []
    error = 0.0
    for i in range(8):
        h = data.history.clone()
        h[:, 0, 1] = i
        seq = n.memory(data, h, model)
        score = n.direct(data, p[:, i, :], model)
        assert torch.equal(seq[-1], score > 0.5)
        error = max(error, float((seq[-2] - score).abs().max()))
        truth.append(seq[-1])
    ref = torch.stack(truth, 1)
    assert torch.equal(ref, allbits) and error < 1e-12
    for idx in (target ^ 1, target, target ^ 1, target):
        assert torch.equal(bitread(byte, idx), ref[ids, idx])
    x, g, _ = n.encode(data)
    signs = n.terms(x, g, model) > 0.5
    approximate = (p * signs[:, None, :]).sum(-1) > 0.5
    return {
        "n": len(ids),
        "correct": int((ref[ids, target] == y.flatten()).sum()),
        "changes": int((ref[ids, target] != ref[ids, target ^ 1]).sum()),
        "bytes": byte.numel(),
        "approx_errors": int((approximate != ref).sum()),
        "max_error": error,
        "chosen": summarize(chosen),
        "fixed": summarize(natural),
        "single": summarize(single_stats),
    }


def wiring(seed):
    gen = torch.Generator().manual_seed(seed)
    u, v = torch.linalg.qr(n.normal(2, gen).T).Q.T
    model = fit(n.general(4096, u, gen), *n.generate(2048, u, v, "standard", gen), gen)
    tests = {k: assess(*n.generate(1024, u, v, k, gen), model) for k in n.MODES}
    return {"seed": seed, "test": tests}


def reduce(rows):
    out = {
        k: sum(r[k] for r in rows)
        for k in ("n", "correct", "bytes", "approx_errors", "changes")
    }
    for k in ("chosen", "fixed", "single"):
        out[k] = {
            j: sum(r[k][j] for r in rows)
            for j in ("lookups", "boundary", "order_comparisons")
        }
        out[k]["hist"] = [
            sum(z) for z in zip(*(r[k]["hist"] for r in rows), strict=True)
        ]
        assert sum(out[k]["hist"]) == out["n"]
    out["max_error"] = max(r["max_error"] for r in rows)

    def gate(items):
        used = sum(r["chosen"]["lookups"] for r in items)
        return used <= 6 * sum(r["n"] for r in items) and used < sum(
            r["fixed"]["lookups"] for r in items
        )

    out["gate"] = gate(rows) and all(
        gate(rows[:i] + rows[i + 1 :]) for i in range(len(rows))
    )
    return out


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {k: reduce([r["test"][k] for r in wires]) for k in n.MODES}
    return {
        "test": test,
        "wires": wires,
        "passed": all(test[k]["gate"] for k in ("standard", "reverse")),
        "exact": True,
        "restored": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
