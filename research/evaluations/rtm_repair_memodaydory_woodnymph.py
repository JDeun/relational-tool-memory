"""WOODNYMPH. Retain one projection or a packed decision table under repair."""

import json

import rtm_repair_memodaydory_sunangel as e
import torch
from rtm_repair_memodaydory_sunangel import C, D, g, m, q, s
from torch.nn import functional as F

SEEDS = range(26701001, 26701009)
SHAPES = torch.tensor([0, 1, 3, 7, 8, 12, 14, 15], dtype=torch.long)


def encode(answers):
    bits = (answers.long() * (2 ** torch.arange(4))).sum(-1)
    matches = bits[..., None] == SHAPES
    assert matches.any(-1).all()
    packed = (matches.long().argmax(-1) * torch.tensor([1, 8, 64])).sum(-1)
    return packed.to(torch.int16)


def decode(packed, i, j):
    value = SHAPES[(packed.long() >> (3 * i)) & 7]
    return ((value >> j) & 1).bool()


def update(logits, w, r):
    post = (logits + w.log()[..., None]).flatten(1).softmax(-1).view_as(logits)
    prob = post.sum(1) @ ((q.SIGNS + 1) / 2)
    return s.combine(prob[..., None], r).squeeze(-1)


def reports(d, p, log, t, net, start):
    # Build only within-device summaries. Neither training nor target labels enter them.
    records = {}
    for name, model in (("internal", net), ("direct", start)):
        logits = model.logits(d.x)
        full = []
        error = 0.0
        answer = []
        for i in range(3):
            a = d._replace(n=(2 * (torch.arange(2) < i) - 1).to(D).expand_as(d.n))
            w = g.create(a, log, t, p).memory
            block = []
            for j in range(4):
                z = a._replace(t=(2 * (torch.arange(3) < j) - 1).to(D).expand_as(d.t))
                pr = update(logits, w, m.route(z, p.law))
                # Full recomputation for auditing; not charged as cached work.
                ref = (
                    net.predict(g.create(z, log, t, p))[0]
                    if name == "internal"
                    else m.direct(z, p, m.belief(z, log, p.law))
                )
                error = max(error, e.agree(pr, ref))
                block.append(pr > 0.5)
                full.append(ref > 0.5)
            answer.append(torch.stack(block, 1))
        decision = torch.stack(answer, 1)
        packed = encode(decision)
        for k, ref in enumerate(full):
            assert torch.equal(decode(packed, k // 4, k % 4), ref)
        hist = torch.bincount(packed.long(), minlength=512)
        records[name] = {
            "counts": hist.tolist(),
            "constant": int(
                (decision.flatten(1) == decision[:, 0, 0, None]).all(1).sum()
            ),
            "n_sensitive": int((decision != decision[:, 0:1]).any(1).any(1).sum()),
            "max_error": error,
            "payload": packed.element_size() * packed.numel(),
        }
    return records


def damage(seed, x, axis, orthogonal=False):
    rng = torch.Generator().manual_seed(seed)
    n = len(x)
    side = torch.randint(2, (n,), generator=rng)
    err = torch.randn(n, 1, generator=rng, dtype=D) * 2
    if orthogonal:
        raw = torch.randn(n, 8, generator=rng, dtype=D)
        direction = F.normalize(raw - (raw @ axis)[:, None] * axis, dim=1)
    else:
        direction = axis
    corrupt = x.clone()
    corrupt[torch.arange(n), side] += err * direction
    return corrupt, side


def inputs(x, u):
    projected = (x @ u).square()
    rest = x.square().sum(2) - projected
    return torch.stack((projected[:, 1] - projected[:, 0], rest[:, 1] - rest[:, 0]), 1)


def learn(x, side, u):
    feats = inputs(x, u)
    std = feats.std(0)
    theta = torch.zeros(2, dtype=D, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=0.05)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(
            (feats / std) @ theta, side.double()
        ).backward()
        opt.step()
    return theta.detach() / std


def select(x, u, weights):
    feat = inputs(x, u)
    # Hold the opposite, presumed intact projection.
    return {
        "learned": ((feat @ weights) <= 0).long(),
        "length": (feat.sum(1) <= 0).long(),
        "axis": (feat[:, 0] <= 0).long(),
        "left": torch.zeros(len(x), dtype=torch.long),
    }


def recover(x, side, held, value, u):
    i = torch.arange(len(x))
    z = x.new_empty(len(x), 2)
    z[i, side] = x[i, side] @ u
    hit = held != side
    z[i[hit], held[hit]] = value[hit]
    z[i[~hit], 1 - side[~hit]] = x[i[~hit], 1 - side[~hit]] @ u
    return z, 1 + (~hit).long()


def read(proj, model, info):
    a, b, d, f = model.coeff
    raw = a * proj[:, None, :] + b * C[None, :, None] * proj.flip(1)[:, None, :]
    logits = (
        raw @ q.SIGNS.T + d * C[:, None] * q.SIGNS.prod(1) + f * C[:, None].square()
    )
    return update(logits, info.memory, info.r)


def edited(d, ask, t, p, axis, net, start, theta, seed, orthogonal=False):
    bad, side = damage(seed, d.x, axis, orthogonal)
    corrupted = d._replace(x=bad)
    log, _, _ = m.acquire(corrupted, ask, p, g.PRICE)
    info = g.create(d, log, t, p)
    raw = bad @ p.axis
    choice = select(bad, p.axis, theta)
    rows = torch.arange(len(bad))
    # The retained state consists of one projected scalar and a side tag.
    keys = ("internal", "direct")
    ref = []
    for item in (d, corrupted):
        ref.append(
            (
                net.predict(g.create(item, log, t, p))[0],
                m.direct(item, p, m.belief(item, log, p.law)),
            )
        )
    error = 0.0
    counts = {}
    for name, held in choice.items():
        value = raw[rows, held].clone()
        for item, idx in ((d, 0), (corrupted, 1), (d, 0)):
            proj, n = recover(item.x, side, held, value, p.axis)
            value = proj[rows, held].clone()
            err = float((proj - item.x @ p.axis).abs().max())
            assert err < 1e-9
            error = max(
                error,
                err,
                e.agree(read(proj, net, info), ref[idx][0]),
                e.agree(read(proj, start, info), ref[idx][1]),
            )
            counts[name] = n
    counts["both"] = torch.ones_like(side)
    counts["none"] = counts["both"] * 2
    stats = {}
    for name, n in counts.items():
        diff = n - counts["learned"]
        stats[name] = {
            "reads": int(n.sum()),
            "gain": int(diff.sum()),
            "best": int(diff.view(-1, 2).sum(1).max()),
        }
    grade = {
        k: s.contrast(ref[1][i].view(-1, 2), ref[0][i].view(-1, 2), t.y.view(-1, 2))
        for i, k in enumerate(keys)
    }
    return {
        "rows": stats,
        "max_error": error,
        "grade": grade,
        "checks": int((log.actions >= 0).sum()),
    }


def wiring(seed):
    axis, plain, p = g.prepare(seed, 1.6)
    normal = m.Law(strength=1.6)
    d, rec, t, _ = g.episode(seed + 3000, 96 * 128, axis, p, normal)
    net = e.fit(p, plain, g.create(d, rec, t, p), "warm")
    start = e.Exchange(p, "warm")
    train = m.trial(seed + 5000, 4096, axis, normal)[0]
    x, side = damage(seed + 6000, train.x, axis)
    weights = learn(x, side, p.axis)
    rows = {}
    with torch.no_grad():
        for i, (name, law) in enumerate(m.LAWS.items()):
            out = {}
            for j, tag in enumerate(("along", "across")):
                n = seed + 20000 + 1000 * i + 10000 * j
                d, ask, t = m.trial(n, 1024, axis, law._replace(strength=1.6))
                if not j:
                    log, _, _ = m.acquire(d, ask, p, g.PRICE)
                    out["report"] = reports(d, p, log, t, net, start)
                out[tag] = edited(
                    d, ask, t, p, axis, net, start, weights, n + 200, bool(j)
                )
            rows[name] = out
    return {"seed": seed, "weights": weights.tolist(), "rows": rows}


def summary(rows):
    report = {}
    for arm in ("internal", "direct"):
        data = [r["report"][arm] for r in rows]
        hist = [sum(v) for v in zip(*(d["counts"] for d in data), strict=True)]
        report[arm] = {
            "n": sum(hist),
            "codes": sum(n > 0 for n in hist),
            "max_error": max(d["max_error"] for d in data),
            **{
                k: sum(d[k] for d in data)
                for k in ("constant", "n_sensitive", "payload")
            },
        }
    result = {"report": report}
    for name in ("along", "across"):
        parts = [r[name] for r in rows]
        totals = q.b.total(parts)
        for a, stats in totals["rows"].items():
            stats["best"] = max(d["rows"][a]["best"] for d in parts)
            stats["leave_pair"] = stats["gain"] - stats["best"]
            stats["leave_wire"] = stats["gain"] - max(
                d["rows"][a]["gain"] for d in parts
            )
        totals["better"] = all(
            totals["rows"][a][test] > 0
            for a in ("left", "axis", "length")
            for test in ("leave_pair", "leave_wire")
        )
        result[name] = totals
    return result


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {k: summary([r["rows"][k] for r in wires]) for k in m.LAWS}
    return {
        "test": test,
        "wires": wires,
        "passed": all(v["along"]["better"] for v in test.values()),
        "restored": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
