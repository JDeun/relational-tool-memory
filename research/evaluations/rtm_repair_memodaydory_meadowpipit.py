"""MEADOWPIPIT. A shielded coordinate and the cost of a later correction."""

import json

import rtm_repair_memodaydory_albatross as a
import torch
from rtm_repair_memodaydory_albatross import D, c, l

SEEDS = range(35701001, 35701009)


def set_score(h, v):
    x = h.clone()
    x[:, 8, 0] = v
    return x


def suffix(net, h, val, policy):
    x = set_score(h, 0 if policy == "delay" else val)
    states = [x]
    for j in (3, 4):
        src = set_score(x, 0) if policy == "shield" else x
        x = net.layer(src, j)
        if policy in ("shield", "protect"):
            x = set_score(x, val)
        if policy == "delay":
            x = set_score(x, val if j == 4 else 0)
        states.append(x)
    return tuple(states)


def compare(old, new, score):
    row = {}
    for j, (before, after) in enumerate(zip(old, new, strict=True), 2):
        assert torch.equal(before[:, :8], after[:, :8])
        diff = before != after
        assert not torch.isnan(before).any() and not torch.isnan(after).any()
        row[str(j)] = {
            "score": int(diff[:, 8, 0].sum()),
            "query": int(diff[:, 8, 1:].sum()),
            "next": int(diff[:, 9].sum()),
            "next_rows": int(diff[:, 9].any(1).sum()),
            "miss": int((set_score(before, score) != after).any(2).any(1).sum()),
        }
    return row


def trial(net, u, axes, mode, rng):
    rules, _ = c.calibration(mode, rng)
    g, _, r, _ = c.generate(mode, 256, rng)
    bad = r.clone()
    bad[:, 0] *= -1
    lam = rules["policy"][c.index(r)].repeat_interleave(2)
    dirty = rules["policy"][c.index(bad)].repeat_interleave(2)
    x, y = a.context(g.repeat_interleave(2), u, rng)
    raw = a.mix(a.decode(x, axes[0])[-1], lam)
    h = torch.cat((x, torch.randn((len(x), 1, 8), generator=rng, dtype=D)), 1)
    for j in (0, 1):
        h = net.layer(h, j)
    evidence = a.decode(h[:, :9], axes[2])[-1]
    v = a.mix(evidence, lam)
    wrong = a.mix(evidence, dirty)
    arms = {
        "direct": raw,
        "inside": v,
        "off": a.mix(evidence, lam * 0),
        "inverted": a.mix(evidence, -lam),
    }
    moves = {}
    for key in ("original", "protect", "shield"):
        clean = suffix(net, h, v, key)
        old = suffix(net, h, wrong, key)
        moves[key] = compare(old, clean, v)
        arms[key] = clean[-1][:, 8, 0]
        if key == "shield":
            ref = old
            for obs, target in ((r, clean), (bad, old), (r, clean)):
                val = a.mix(
                    evidence, rules["policy"][c.index(obs)].repeat_interleave(2)
                )
                ref = tuple(set_score(s, val) for s in ref)
                assert all(torch.equal(z, w) for z, w in zip(ref, target, strict=True))
            for score, state in ((v, clean), (wrong, old)):
                alt = suffix(net, h, score, "delay")
                assert torch.equal(alt[-1], state[-1])
                if state is clean:
                    arms["delayed"] = alt[-1][:, 8, 0]
    assert torch.equal(v, arms["protect"]) and torch.equal(v, arms["shield"])
    pred = (arms["shield"] > 0).view(-1, 2)
    return {
        "moves": moves,
        "changed": int(((v > 0) != (wrong > 0)).sum()),
        "arms": {
            k: l.counts(pred, (z > 0).view(-1, 2), (y > 0).view(-1, 2))
            for k, z in arms.items()
        },
    }


@torch.inference_mode()
def wiring(seed):
    rng = torch.Generator().manual_seed(seed + 100)
    cfg, w, _ = a.fixture(seed, rows=1, length=10)
    net = a.Dory(cfg, w, a.recurrent)
    u = a.vector(rng)
    axes = a.train(net, u, rng)
    x, y = a.context(torch.ones(512, dtype=D), u, rng)
    base = a.original(net, x, axes)
    assert torch.equal(base, a.replace(net, x, axes))
    return {
        "seed": seed,
        "general": int(((base > 0) == (y > 0)).sum()),
        "test": {k: trial(net, u, axes, k, rng) for k in a.MODES},
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {}
    for mode in a.MODES:
        rows = [r["test"][mode] for r in wires]
        moves = {
            k: {
                j: {v: sum(r["moves"][k][j][v] for r in rows) for v in fields}
                for j, fields in item.items()
            }
            for k, item in rows[0]["moves"].items()
        }
        test[mode] = {
            "moves": moves,
            "changed": sum(v["changed"] for v in rows),
            "arms": l.reduce([r["arms"] for r in rows]),
        }
    wins = {
        k: all(l.wins(test[m]["arms"], k) for m in a.MODES[:-1])
        for k in test["base"]["arms"]
    }
    return {
        "wires": wires,
        "test": test,
        "wins": wins,
        "general": sum(w["general"] for w in wires),
        "preserved": True,
        "restored": True,
        "local": all(
            not v["miss"] for r in test.values() for v in r["moves"]["shield"].values()
        ),
        "benefit": wins["original"],
        "candidate": wins["direct"]
        and wins["delayed"]
        and all(r["moves"]["shield"]["4"]["next"] > 0 for r in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
