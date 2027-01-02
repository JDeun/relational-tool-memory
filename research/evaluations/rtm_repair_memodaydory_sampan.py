"""SAMPAN. Fit a policy-preserving 4-bit code before the corrected record arrives."""

import json
import sys
from pathlib import Path
from typing import NamedTuple

import rtm_repair_memodaydory_ratline as r
import rtm_repair_memodaydory_sextant as train
import torch
from rtm_repair_memodaydory_ratline import c, difference, n, p, require, w

BITS = 4
STYLES = ("round", "current", "robust")


class Dictionary(NamedTuple):
    # Decision state per tool, per four-bit code. No row labels or signals.
    pick: torch.Tensor
    action: torch.Tensor
    value: torch.Tensor


def change(log, at):
    if at not in (0, 1, 2):
        raise ValueError("Only past signals may change")
    s = log.s.clone()
    s[:, at, 0] ^= 1
    return log._replace(s=s)


def dictionary(log, table):
    single = len(table) == 1
    objective = "single" if single else "balanced"
    pi, prob = p.filter_log(log)
    matrix = c.matrix(pi, table)
    grid = c.masses(c.pair(torch.arange(16), BITS))
    # tool, code, branch, output
    y = torch.einsum("cu,tluo->tclo", grid, matrix)
    t, m, k, _ = y.shape
    a = n.plan(y.flatten(0, 1), prob.repeat_interleave(m, 0), objective)
    pick = a.pick.view(t, m)
    action = a.action.view(t, m, k)
    # Net utility per point mass in display coordinates.
    if single:
        utilities = matrix
    else:
        utilities = (1 + 3 * matrix - matrix.flip(-1)) / 4
    utility = utilities.transpose(1, 2).gather(
        -1, action.permute(0, 2, 1)[:, None].expand(-1, 4, -1, -1)
    )
    weighted = utility.permute(0, 3, 2, 1) * prob[:, None, :, None]
    active = (torch.arange(k) + 1) // 2
    value = (weighted * (active[None, None, :] == pick[:, :, None])[..., None]).sum(
        2
    ) - (pick > 0).double()[:, :, None] / 32
    if single:
        obj = y.amax(-1)
    else:
        obj = n.m._terminal(y, "balanced")[1]
    opt = torch.cat(
        [
            obj[:, :, :1],
            (obj[:, :, 1:] * prob[:, None, 1:]).unflatten(2, (-1, 2)).sum(3) - 1 / 32,
        ],
        2,
    )
    difference((value * grid[None]).sum(-1), opt.amax(2))
    return Dictionary(pick, action, value)


def choose(margins, ids, books):
    nearest = c.encode(margins, BITS).long()
    mass = c.masses(margins)

    def score(v):
        return (v[ids] * mass[:, None, :]).sum(2)

    here = score(books[0].value)
    both = score(torch.stack([b.value for b in books]).mean(0))

    def best(z):
        near = z.gather(1, nearest[:, None])[:, 0]
        good = near >= z.amax(1) - 1e-12
        return torch.where(good, nearest, n.m._best(z))

    selected = torch.stack([nearest, best(here), best(both)], 1)
    local = here.gather(1, selected)
    shared = both.gather(1, selected)
    require(
        (shared[:, 2] >= shared.amax(1) - 1e-12).all()
        and (local[:, 1] >= local.amax(1) - 1e-12).all(),
        "Inferior code",
    )
    summary = {
        "n": len(ids),
        "local": local.sum(0).tolist(),
        "average": shared.sum(0).tolist(),
        "changed": (selected != selected[:, :1]).sum(0).tolist(),
    }
    return {
        k: r.pack(z.to(torch.uint8), BITS)
        for k, z in zip(STYLES, selected.T, strict=True)
    }, summary


def estimates(net, coef, x, ids, table, log):
    kind = "single" if len(table) == 1 else "joint"
    pi, _ = p.filter_log(log)
    d = c.Features(*c.features(net, x, coef), c.relation(pi[:, 0], table)[ids])
    a = d.logits.sigmoid()

    def mix(pred, key):
        return torch.lerp(a, pred.sigmoid(), coef[kind + key + "4Alpha"])

    tag = kind + "early"
    theta = coef[tag]
    _, _, _, y, tri, err = r.early(net, d, theta)
    out = {"internal": mix(y, "early"), "exact": mix(tri, "early"), "direct": a}
    for key in c.HEADS[1:]:
        out[key] = mix(c.predict(net, d, coef[kind + key], key), key)
    for key in ("removed", "identity"):
        out[key] = mix(c.predict(net, d, theta, "early", key), "early")
    flip = pi[:, 0].roll(pi.size(-1) // 2, -1)
    rev = d._replace(x=c.relation(flip, table)[ids])
    out["reversed"] = mix(c.predict(net, rev, theta, "early"), "early")
    _, v, u, t = (d.r[:, :4] + d.r[:, 4:]).unbind(1)
    out["bins"] = torch.stack([u + t, v + t], 1).clamp(0, 1)
    return out, err


def name(key, style):
    return key if style == "robust" else key + "_" + style


def retain(net, coef, x, ids, log, table):
    forecasts, err = estimates(net, coef, x, ids, table, log)
    scenarios = [log, *[change(log, i) for i in range(3)]]
    books = [dictionary(z, table) for z in scenarios]
    packets = {}
    quality = {}
    for k, m in forecasts.items():
        codes, quality[k] = choose(m, ids, books)
        for style, packet in codes.items():
            require(packet.numel() * 2 == len(ids), "Storage")
            packets[name(k, style)] = packet
    for style in STYLES:
        require(
            torch.equal(
                packets[name("internal", style)], packets[name("exact", style)]
            ),
            "Compiled code",
        )
    sizes = {
        key: sum(getattr(z, key).numel() for z in books) for key in books[0]._fields
    }
    return packets, quality, sizes, err


def apply(book, packet, tools):
    code = r.unpack(packet, BITS).long()
    return n.Plan(book.action[tools, code], book.pick[tools, code])


def restore(packet, tools, log, table):
    # The decoder receives a single record and one packed input.
    books = []
    for _ in range(4):
        books.append(dictionary(log, table))
        log = change(log, 1)
    for i in range(2):
        require(
            all(torch.equal(a, b) for a, b in zip(books[i], books[i + 2], strict=True)),
            "Dictionary replay",
        )
    plans = [
        {k: apply(book, data, tools) for k, data in packet.items()} for book in books
    ]
    for i in range(2):
        for k, v in plans[i].items():
            require(
                all(torch.equal(a, b) for a, b in zip(v, plans[i + 2][k], strict=True)),
                "Plan replay",
            )
    return plans[:2]


def examine(net, coef, env, v, rho):
    result = {}
    for modes in p.REQUESTS:
        obj = "single" if len(modes) == 1 else "balanced"
        table = p.first(modes)
        good, response = p.observe(env, modes, rho)
        old = change(good, 1)
        packets, quality, size, err = retain(net, coef, v.x, v.tools, old, table)
        original, repaired = restore(packets, v.tools, old, table)
        # No predictions are sent from the original to the corrected query.
        y = p.target(env, v, modes)
        groups = n.groups(v, env, rho, modes, good)
        groups.update(weak=v.strength == 0, strong=v.strength == 1)
        data = {"quality": quality, "table": size, "maxError": err}
        for key, policies in (("original", original), ("corrected", repaired)):
            rows = n.assess(policies, response[v.tools], y, v.tools, groups, obj)
            for method, item in rows.items():
                if "_" in method:
                    del item["groups"]
            data[key] = rows
        deltas = {}
        for key, plan in original.items():
            second = repaired[key]
            x = n.correct(n.select(plan, response[v.tools]), y, obj)
            z = n.correct(n.select(second, response[v.tools]), y, obj)
            deltas[key] = {
                "fixed": int((~x & z).sum()),
                "lost": int((x & ~z).sum()),
                "pairFixed": int((~x.all(1) & z.all(1)).sum()),
                "pairLost": int((x.all(1) & ~z.all(1)).sum()),
                "choice": int((plan.pick != second.pick).sum()),
                "action": int((plan.action != second.action).any(1).sum()),
            }
        data["edits"] = deltas
        result["solo" + str(modes[0]) if len(modes) == 1 else "joint"] = data
    return result


def aggregate(items):
    output = {
        stage: n.aggregate([i[stage] for i in items])
        for stage in ("original", "corrected")
    }
    output["edits"] = {
        k: n.co.add([i["edits"][k] for i in items]) for k in items[0]["edits"]
    }
    quality = {}
    for key in items[0]["quality"]:
        records = [i["quality"][key] for i in items]
        total = sum(x["n"] for x in records)
        pooled = {
            k: [sum(z) for z in zip(*(i[k] for i in records), strict=True)]
            for k in ("local", "average", "changed")
        }
        for field in ("local", "average"):
            pooled[field] = [v / total for v in pooled[field]]
        quality[key] = {"n": total, **pooled}
    output["quality"] = quality
    return output


@torch.no_grad()
def report(file):
    params = json.loads(Path(file).read_text())
    by_seed = {}
    for seed in train.SEEDS:
        fit = w.fit.load(params[str(seed)])
        net = w.fit.network(seed)
        env = p.world(seed, 1)
        panels = {
            scope + str(rho): examine(net, fit, env, v, rho)
            for scope, v in c.scenes(seed, 1, env).items()
            for rho in (0, 1)
        }
        by_seed[seed] = panels
    parts = [t for panels in by_seed.values() for t in panels.values()]
    solo = aggregate([t[q] for t in parts for q in ("solo0", "solo1")])
    joint = aggregate([t["joint"] for t in parts])
    wins = [
        k
        for k, x in solo["corrected"].items()
        if x["everyIndividual"]
        and joint["corrected"][k]["everyIndividual"]
        and joint["corrected"][k]["everyPair"]
    ]
    keys = set(solo["corrected"]) - {"internal"}
    return {
        "single": solo,
        "joint": joint,
        "bySeed": by_seed,
        "winsEveryPanel": wins,
        "passes": set(wins) == keys,
        "passesExceptExact": (keys - {"exact"}) <= set(wins),
        "styleOrder": STYLES,
        "groupColumns": [
            "n",
            "hits",
            "pairs",
            "fixed",
            "lost",
            "pairFixed",
            "pairLost",
            "checks",
        ],
        "maxError": max(t["maxError"] for panel in parts for t in panel.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            report(sys.argv[1]), sort_keys=True, allow_nan=False, separators=(",", ":")
        )
    )
