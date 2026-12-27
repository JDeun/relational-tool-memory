"""Pay for each requested value and track reopening after retagging."""

import json

import rtm_repair_memodaydory_purpleheron as u
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_purpleheron import D, r, t

SEEDS = range(41001001, 41001007)
TOOLS = torch.tensor(
    [
        [0.74, 0.79],
        [0.19, 0.58],
        [0.64, 0.16],
        [0.36, 0.9],
        [0.07, 0.45],
        [0.89, 0.75],
        [0.22, 0.95],
        [0.82, 0.11],
    ],
    dtype=D,
)


def make(g, k, params, env, axis, tools):
    e = env.repeat_interleave(2)
    addresses, tags = t.sample(g, tools[e], k)
    q = torch.randint(k, (len(env),), generator=g).repeat_interleave(2)
    bits = (r.coins(g, len(e), 4) * 2 - 1).to(D)
    x = bits[:, :, None] * axis + 0.55 * r.rand(g, len(e), 4, 5)
    y = torch.full_like(bits[:, 0], -1.0)
    for j in range(4):
        y = torch.where(addresses[:, j] == q, bits[:, j], y)
    raw = {
        "e": e,
        "tags": tags,
        "params": params[e],
        "signal": x,
        "q": F.one_hot(q, 3).to(D),
        "y": y,
    }
    return u.evidence(raw, k)


ORDERS = ("time", "recent", "mass")


def select(weights, z, w, order, known=None):
    n = len(z)
    cache = torch.full_like(weights, float("nan")) if known is None else known.clone()
    count = torch.zeros(n, dtype=torch.long)
    idx = torch.arange(4).expand(n, 4)
    if order == "recent":
        idx = idx.flip(1)
    if order == "mass":
        idx = weights.argsort(dim=1, descending=True, stable=True)
    complete = []
    for step in range(5):
        missing = cache.isnan()
        lower = (weights * cache.nan_to_num()).sum(1)
        upper = lower + (weights * missing).sum(1)
        active = (lower <= 0.5) & (upper > 0.5)
        complete.append(int(active.sum()))
        if not active.any():
            break
        if step == 4:
            raise AssertionError("unresolved")
        rows = active.nonzero().flatten()
        rank = missing.gather(1, idx).long().argmax(1)
        cols = idx[rows, rank[rows]]
        cache[rows, cols] = (z[rows, cols] @ w).sigmoid()
        count[rows] += 1
    assert int(count.sum()) == sum(complete)
    return lower > 0.5, cache, count


def mass(x):
    return (x["q"][:, None] * x["last"]).sum(2)


def tally(a, b, e):
    def batches(v):
        return [int((v.view(-1, 16).amax(1) >= i).sum()) for i in range(1, 5)]

    return {
        "n": len(a),
        "first": int(a.sum()),
        "total": int((a + b).sum()),
        "skip": int((a == 0).sum()),
        "reopened": int((b > 0).sum()),
        "batches": batches(a),
        "edits": batches(b),
        "correct": int(e.sum()),
    }


def audit(clean, k, w):
    tags = clean["tags"].clone()
    tags[:, ::2] = (tags[:, ::2] - 1) % k
    raw = u.evidence(dict(clean, tags=tags), k)
    m0, m1 = mass(raw), mass(clean)
    z = raw["signal"]
    reads = {}
    for name in ORDERS:
        initial, cache, n = select(m0, z, w, name)
        fixed, _, b = select(m1, z, w, name, cache)
        assert torch.equal(initial, t.direct(w, raw) > 0.5)
        assert torch.equal(fixed, t.direct(w, clean) > 0.5)
        ok = fixed == (raw["y"] > 0)
        reads[name] = {
            tag: tally(n[mask], b[mask], ok[mask])
            for tag, mask in (("known", raw["e"] < 6), ("new", raw["e"] >= 6))
        }
    return reads


def experiment(seed):
    g = torch.Generator().manual_seed(seed)
    axis = r.rand(g, 5)
    axis = axis / axis.norm()
    cal = {k: t.calibrate(g, TOOLS, k=k) for k in (2, 3)}
    data = u.joined(
        [
            make(g, k, cal[k], torch.arange(6).repeat_interleave(128), axis, TOOLS)
            for k in (2, 3)
        ]
    )
    ids = torch.randint(len(data["e"]), (96, 64), generator=g)
    w = t.directtrain(data, ids)
    return {
        str(k): audit(
            make(g, k, cal[k], torch.arange(8).repeat_interleave(128), axis, TOOLS),
            k,
            w,
        )
        for k in (2, 3)
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [experiment(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
