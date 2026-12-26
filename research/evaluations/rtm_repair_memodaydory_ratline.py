"""RATLINE. Plan from packed evidence. Check editing with and without a second read."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_clinker as c
import rtm_repair_memodaydory_pennon as n
import torch
from rtm_repair_memodaydory_chock import cache
from rtm_repair_memodaydory_clinker import p, w
from rtm_repair_memodaydory_coaster import difference, require


def pack(code, bits):
    """Store four nonnegative codes as two or three bytes, low code first."""
    c.levels(bits)
    if code.ndim != 1 or len(code) % 4 or code.dtype != torch.uint8:
        raise ValueError("Expected groups of four uint8 codes")
    group = (code.view(-1, 4).long() << (bits * torch.arange(4))).sum(1)
    return (group[:, None] >> (8 * torch.arange(bits // 2))).to(torch.uint8).flatten()


def unpack(buffer, bits):
    c.levels(bits)
    group = (buffer.view(-1, bits // 2).long() << (8 * torch.arange(bits // 2))).sum(1)
    return (
        ((group[:, None] >> (bits * torch.arange(4))) & ((1 << bits) - 1))
        .flatten()
        .to(torch.uint8)
    )


def explicit(pi, table, independent=False):
    """Independent finite-state sum, including the joint sensor error law."""
    k = 1 << len(table)
    y = pi.new_zeros(*pi.shape[:-1], 4, k)
    for g in (0, 1):
        weights = (12, 0, 0, 4) if g and not independent else (9, 3, 3, 1)
        for r in range(k):
            for u in range(4):
                for e, weight in enumerate(weights):
                    setting = u ^ e ^ (2 * g)
                    answer = r if setting == 3 else 0
                    if setting != 3:
                        for row in table:
                            answer = 2 * answer + int(row[setting] > 0)
                    y[..., u, answer] += pi[..., g * k + r] * (weight / 16)
    return y


def decode(buffer, bits, table, tools):
    code = unpack(buffer, bits)
    return c.outcomes(c.masses(c.pair(code, bits)), table[tools])


def quantize(d, logits, coef, tag, bits):
    return c.encode(
        torch.lerp(
            d.logits.sigmoid(), logits.sigmoid(), coef[tag + str(bits) + "Alpha"]
        ),
        bits,
    )


def early(net, d, theta):
    z = c.write(d, theta)
    pref = c.layout(d.cue, z, "early")
    state = cache.prepare(net, pref)
    h = net.layer(torch.cat((pref, d.r[:, None]), 1), 0)[:, -1]
    other = cache.finish(net, state, d.r)
    return (
        z,
        state,
        h,
        c.logits(d, theta, h - d.r),
        c.logits(d, theta, other - d.r),
        difference(h, other),
    )


def laws(net, coef, kind, d, tools, pi, table, bits):
    before = pi[:, 0]
    tag = kind + "early"
    theta = coef[tag]
    _, _, _, y, exact, err = early(net, d, theta)
    raw = {
        "internal": quantize(d, y, coef, tag, bits),
        "exact": quantize(d, exact, coef, tag, bits),
        "raw": c.encode(y.sigmoid(), bits),
        "direct": c.encode(d.logits.sigmoid(), bits),
    }
    require(torch.equal(raw["internal"], raw["exact"]), "Exact code")
    first = d.r[:, :4] + d.r[:, 4:]
    _, b, e, f = first.unbind(-1)
    raw["bins"] = c.encode(torch.stack([e + f, b + f], 1), bits)
    for key in ("removed", "identity"):
        raw[key] = quantize(d, c.predict(net, d, theta, "early", key), coef, tag, bits)
    opposite = d._replace(
        x=c.relation(before.roll(before.size(-1) // 2, -1), table)[tools]
    )
    raw["reversed"] = quantize(
        d, c.predict(net, opposite, theta, "early"), coef, tag, bits
    )
    for key in c.HEADS[1:]:
        u = kind + key
        pred = c.predict(net, d, coef[u], key)
        raw[key] = quantize(d, pred, coef, u, bits)
        if key in c.POSITIONS:
            pref = c.layout(d.cue, c.write(d, coef[u]), key)
            tri = cache.finish(net, cache.prepare(net, pref), d.r)
            x = c.logits(d, coef[u], tri - d.r)
            err = max(err, difference(x, pred))
            require(torch.equal(raw[key], quantize(d, x, coef, u, bits)), "Other slot")
    matrix = c.matrix(pi, table)
    independent = c.matrix(pi, table, True)
    err = max(
        err,
        difference(matrix, explicit(pi, table)),
        difference(independent, explicit(pi, table, True)),
    )
    forecast = {}
    distinct = {}
    for key, code in raw.items():
        packed = pack(code, bits)
        require(
            packed.numel() * 8 == len(tools) * bits
            and torch.equal(code, unpack(packed, bits)),
            "Packed code",
        )
        forecast[key] = decode(packed, bits, matrix, tools)
        distinct[key] = len(code.unique())
    forecast["independent"] = decode(
        pack(raw["direct"], bits), bits, independent, tools
    )
    forecast["continuous"] = c.outcomes(d.r[:, :4], matrix[tools])
    require(torch.equal(forecast["internal"], forecast["exact"]), "Exact law")
    return forecast, distinct, err


def restore(net, coef, kind, features, tools, log, table, modes, bits, tool):
    tag = kind + "early"
    objective = "single" if kind == "single" else "balanced"

    def replay(event):
        pi, prob = p.filter_log(event)
        d = c.Features(*features, c.relation(pi[:, 0], table)[tools])
        z, mem, h, y, _, _ = early(net, d, coef[tag])
        code = quantize(d, y, coef, tag, bits)
        matrix = c.matrix(pi, table)
        out = decode(pack(code, bits), bits, matrix, tools)
        a = n.plan(out, prob[tools], objective)
        return {
            "posterior": pi[tools, 0],
            "z": z,
            "state": mem.state,
            "tail": mem.tail,
            "h": h,
            "code": code,
            "probability": out,
            "before": a.action[:, 0],
            "choice": a.pick,
            "branches": a.action,
        }

    def retained(packet, entry):
        pi, prob = p.filter_log(entry)
        out = decode(packet, bits, c.matrix(pi, table), tools)
        a = n.plan(out, prob[tools], objective)
        return {
            "probability": out,
            "before": a.action[:, 0],
            "choice": a.pick,
            "branches": a.action,
        }

    old = replay(log)
    packet = pack(old["code"], bits)
    changed = n.amend(log, tool, modes)
    fixed = replay(changed)
    thin = retained(packet, changed)
    undo = n.amend(changed, tool, modes)
    redo = n.amend(undo, tool, modes)
    restored = replay(undo)
    again = replay(redo)
    scope = (tools == tool) & (0 in modes)
    stats = {"affected": int(scope.sum()), "checked": len(tools)}

    def changed_rows(a, b):
        different = (a != b).reshape(len(tools), -1).any(1)
        require(not different[~scope].any(), "Unexpected cross-talk")
        return int(different.sum())

    for key, value in old.items():
        require(
            torch.equal(value, restored[key]) and torch.equal(fixed[key], again[key]),
            "Replay",
        )
        stats[key] = changed_rows(value, fixed[key])
    back, reapplied = retained(packet, undo), retained(packet, redo)
    for key, item in thin.items():
        require(
            torch.equal(old[key], back[key]) and torch.equal(item, reapplied[key]),
            "Retained replay",
        )
        stats["stale" + key] = changed_rows(item, fixed[key])
    return stats


def build(net, coef, x, tools, log, modes, bits, tool):
    kind = "single" if len(modes) == 1 else "joint"
    table = p.first(modes)
    pi, prob = p.filter_log(log)
    features = c.features(net, x, coef)
    d = c.Features(*features, c.relation(pi[:, 0], table)[tools])
    outcomes, distinct, err = laws(net, coef, kind, d, tools, pi, table, bits)
    plans = {}
    for objective in ("single",) if kind == "single" else n.m.CRITERIA:
        plans[objective] = {
            k: n.plan(v, prob[tools], objective) for k, v in outcomes.items()
        }
    history = restore(net, coef, kind, features, tools, log, table, modes, bits, tool)
    return plans, history, distinct, err


def examine(net, coef, v, env, rho, bits, tool):
    result = {}
    for modes in p.REQUESTS:
        log, response = p.observe(env, modes, rho)
        plans, history, distinct, err = build(
            net, coef, v.x, v.tools, log, modes, bits, tool
        )
        # Evaluation metadata and actual signals appear only after all plans are fixed.
        label = p.target(env, v, modes)
        filters = n.groups(v, env, rho, modes, log)
        filters.update(weak=v.strength == 0, strong=v.strength == 1)
        for i in range(3):
            filters["sensorErrors" + str(i)] = v.errors.sum(1) == i
        rows = {
            k: n.assess(z, response[v.tools], label, v.tools, filters, k)
            for k, z in plans.items()
        }
        name = "joint" if len(modes) == 2 else "solo" + str(modes[0])
        result[name] = {
            "rows": rows,
            "maxError": err,
            "distinct": distinct,
            "history": history,
        }
    return result


def summary(panels):
    out = n.summary(panels)
    wins = set(out["winsEveryPanel"])
    out["passesSameBitsExceptReplay"] = wins >= (
        set(out["single"]) - {"internal", "exact", "continuous"}
    )
    return out


@torch.no_grad()
def report(file):
    params = json.loads(Path(file).read_text())
    seeds = {}
    totals = {}
    for i, seed in enumerate(c.SEEDS[:-1]):
        net = w.fit.network(seed)
        coef = w.fit.load(params[str(seed)])
        env = p.world(seed, 1)
        scenes = c.scenes(seed, 1, env)
        scores = {
            bits: {
                name + str(rho): examine(net, coef, v, env, rho, bits, i)
                for name, v in scenes.items()
                for rho in (0, 1)
            }
            for bits in c.BITS
        }
        seeds[seed] = {
            "panels": scores,
            "mixture": {k: float(v) for k, v in coef.items() if k.endswith("Alpha")},
        }
    for bits in c.BITS:
        totals[bits] = summary(
            [
                panel
                for item in seeds.values()
                for panel in item["panels"][bits].values()
            ]
        )
    return {
        "bySeed": seeds,
        "totals": totals,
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
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            report(sys.argv[1]), sort_keys=True, allow_nan=False, separators=(",", ":")
        )
    )
