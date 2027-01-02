"""MANUCODE. A fixed budget for acquiring evidence after a corrected report."""

import json

import rtm_repair_memodaydory_reedling as r
import torch
from rtm_repair_memodaydory_reedling import l, m, n

SEEDS = range(34901001, 34901009)
CASES = {k: v for k, v in r.CASES.items() if k != "blind"}


def utility(first, B, cal):
    z = cal.sort().values
    suffix = torch.cat((z.flip(0).cumsum(0).flip(0), z.new_zeros(1)))
    count = len(z)
    cutoff = torch.searchsorted(z, first.abs() / B.clamp_min(1e-30), right=True)
    return (B * suffix[cutoff] - first.abs() * (count - cutoff)).clamp_min(0) / (
        2 * count
    )


def case(params, u, v, g, model, anchor, rates, cal):
    rid = n.rand(2048, g)
    hist = m.history(rid, *params, g)
    bad = hist.clone()
    bad[:, 0] ^= 1
    world, y = r.dataset(rid, u, v, g)
    dirty = m.posterior(bad, *params)
    a = r.run(world, dirty, "adapter", model, anchor, rates)[4]
    x, f, k = r.fetch(world, a)
    t = r.model_score("adapter", model, anchor, x, f, k, True)
    index = torch.arange(len(t))

    def state(reports):
        belief = m.posterior(reports, *params)
        po = r.route(world.perm, belief)
        score = r.scores(*r.merge(po), rates)
        b = r.arg(score)
        first = score[index, a] * t
        B = score[index, b]
        return belief, po, score, b, first, B, utility(first, B, cal)

    original = state(bad)
    current = state(hist)
    _, po, _, b, first, B, value = current
    changed = a != b
    rank = {
        "value": value,
        "uncertain": -first.abs(),
        "strength": B,
        "gap": B - first.abs(),
        "random": m.rand(first.shape, g),
    }
    limit = min(int(changed.sum()), 256)
    chosen = {
        key: val.masked_fill(~changed, -torch.inf).argsort(
            descending=True, stable=True
        )[:limit]
        for key, val in rank.items()
    }
    chosen["all"] = changed.nonzero().flatten()
    arms = {"none": first}
    for key, idx in chosen.items():
        assert changed[idx].all()
        obs = world.potential[idx, b[idx]]
        flag = world.flags[idx, b[idx]]
        z = r.model_score("adapter", model, anchor, obs, flag, r.KIND[b[idx]], True)
        out = first.clone()
        out[idx] += B[idx] * z
        arms[key] = out
        if key != "value":
            continue
        only = first.clone()
        only[idx] = B[idx] * z
        arms["new_only"] = only

        def compute(p, actions, evidence):
            return (
                r.MASK.T[actions[p]]
                * rates[r.KIND[actions[p]]][:, None]
                * evidence[:, None]
            )

        left = compute(idx, a, t[idx])
        right = compute(idx, b, z)
        ext = first.clone()
        ext[idx] = (
            ((1 + left) * (1 + right) - (1 - left) * (1 - right)) * po[idx]
        ).sum(1) / 2
        assert torch.allclose(ext, out, atol=1e-12, rtol=0) and torch.equal(
            ext > 0, out > 0
        )
        arms["direct"] = ext
        for records, goal, answer in (
            (hist, current, out),
            (bad, original, original[4]),
            (hist, current, out),
        ):
            replay = state(records)
            assert all(torch.equal(x, y) for x, y in zip(replay, goal, strict=True))
            val = replay[4].clone()
            if records is hist:
                val[idx] += replay[5][idx] * z
            assert torch.equal(val, answer)
    pred = (arms["value"] > 0).view(-1, 2)
    return {
        "changed": int(changed.sum()),
        "used": limit,
        "mismatch": int(((arms["all"] > 0) != (arms["value"] > 0)).sum()),
        "arms": {k: l.counts(pred, (x > 0).view(-1, 2), y) for k, x in arms.items()},
    }


def wiring(seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    u, v = torch.linalg.qr(n.normal(2, g).T).Q.T
    models, anchor, weights = r.train(u, v, g)
    model = models["adapter"]
    with torch.no_grad():
        kind = torch.randint(2, (1024,), generator=g)
        flag, x = r.readings(
            r.signs((1024,), g), torch.ones(1024, dtype=n.D), kind, u, v, g
        )
        cal = r.model_score("adapter", model, anchor, x, flag, kind, True).abs()
        return {
            "seed": seed,
            "test": {
                k: case(params, u, v, g, model, anchor, weights["adapter"], cal)
                for k, params in CASES.items()
            },
        }


def study(seeds=SEEDS):
    wires = [wiring(s) for s in seeds]
    test = {}
    for k in CASES:
        items = [w["test"][k] for w in wires]
        test[k] = {j: sum(r[j] for r in items) for j in ("changed", "used", "mismatch")}
        test[k]["arms"] = l.reduce([r["arms"] for r in items])
    wins = {
        key: all(l.wins(test[k]["arms"], key) for k in ("base", "weak"))
        for key in test["base"]["arms"]
    }
    return {
        "wires": wires,
        "test": test,
        "wins": wins,
        "passed": wins["random"] and wins["uncertain"],
        "candidate": wins["direct"],
        "restored": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
