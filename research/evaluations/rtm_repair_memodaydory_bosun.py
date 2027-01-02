"""BOSUN. Evaluate compressed evidence before and after one targeted intervention."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import rtm_repair_memodaydory_cutter as u
import rtm_repair_memodaydory_pennon as n
import torch
from rtm_repair_memodaydory_cutter import c, cache, p, require, w


class Result(NamedTuple):
    code: torch.Tensor
    forecast: torch.Tensor
    prob: torch.Tensor


def pack(code):
    require(
        code.ndim == 1 and len(code) % 4 == 0 and code.min() >= 0 and code.max() < 4,
        "Binary pairs",
    )
    return (code.view(-1, 4) << (2 * torch.arange(4))).sum(1).byte()


def unpack(packet):
    return ((packet[:, None].long() >> (2 * torch.arange(4))) & 3).flatten()


def decode(b, ids, code, e=0.125):
    kept = unpack(pack(code))
    require(torch.equal(code, kept), "Packed memory")
    return Result(kept, u.score_grid(b, e)[ids, kept], b.prob[ids])


def low_risk(q, b, ids):
    cost = u.risk(b)[1][ids]
    return n.m._best(-(q[:, :, None] * cost).sum(1))


def direct(d, b, ids):
    soft = d.r[:, :4]
    bins = soft + d.r[:, 4:]
    return {
        "sign": soft.argmax(-1),
        "hist": bins.argmax(-1),
        "minimum": low_risk(soft, b, ids),
        "freqMinimum": low_risk(bins, b, ids),
    }


def all_codes(net, coeff, d, b, modes, ids):
    kind = u.kind(modes)
    codes = direct(d, b, ids)
    for key in u.HEADS:
        theta = coeff[kind + key]
        pred = u.scores(net, d, theta, key)
        codes[key] = pred.argmax(-1)
        if key in ("early", "late", "present"):
            alt = u.scores(net, d, theta, key, explicit=True)
            require(
                (pred - alt).abs().max() < 1e-9
                and torch.equal(alt.argmax(-1), codes[key]),
                "Equivalent expansion",
            )
            if key == "early":
                codes["exact"] = alt.argmax(-1)
    theta = coeff[kind + "early"]
    for key in ("removed", "identity"):
        codes[key] = u.scores(net, d, theta, "early", key).argmax(-1)
    opposite = b.posterior[:, 0].roll(2 ** len(modes), dims=-1)
    rev = d._replace(x=c.relation(opposite, p.first(modes))[ids])
    codes["reversed"] = u.scores(net, rev, theta, "early").argmax(-1)
    return codes


def alternatives(net, coeff, raw, log, modes, ids):
    kind = u.kind(modes)
    b = u.bank(log, coeff["rate"], modes)
    d = u.feature(raw, b, modes, ids)
    codes = all_codes(net, coeff, d, b, modes, ids)
    result = {k: decode(b, ids, code) for k, code in codes.items()}
    for name, e in [("uncertain", 0.25), ("certain", 0.0)]:
        result[name] = decode(b, ids, codes["early"], e)
    for key, q in [("soft", d.r[:, :4]), ("frequency", d.r[:, :4] + d.r[:, 4:])]:
        result[key] = Result(
            torch.full_like(ids, -1), c.outcomes(q, b.matrix[ids]), b.prob[ids]
        )
    for name, rate in [
        ("neutral", torch.full_like(u.CONTEXT, 0.5)),
        ("opposite", 1 - coeff["rate"]),
        ("known", u.CONTEXT),
    ]:
        counter = u.bank(log, rate, modes)
        changed = u.feature(raw, counter, modes, ids)
        code = u.scores(net, changed, coeff[kind + "early"], "early").argmax(-1)
        result[name] = decode(counter, ids, code)
        result[name + "Fixed"] = decode(counter, ids, codes["early"])
    return result


def plan(r, modes):
    return n.plan(r.forecast, r.prob, "single" if len(modes) == 1 else "balanced")


def label(v, y, modes):
    x = (v.displayed > 0).long()
    first = x[:, 0] ^ y.final[v.tools]
    second = x[:, 1]
    setting = 2 * first + second
    table = torch.tensor([[0, 1, 1], [0, 0, 1]])[list(modes)]
    truth = torch.cat(
        (table.expand(len(x), -1, -1), y.reply[v.tools][:, list(modes), None]), 2
    )
    val = truth.gather(2, setting[:, None, None].expand(-1, len(modes), 1)).squeeze(-1)
    return (val * (2 ** torch.arange(len(modes) - 1, -1, -1))).sum(-1)


def metrics(r, policy, ids, y, actual, modes):
    row = torch.arange(len(ids))
    random = y.time[ids]
    first = torch.zeros_like(random)
    outcomes = torch.cat([first[:, None], y.audit[ids]], 1)
    colmask = 2 * torch.stack([first, random, policy.pick], 1) - 1
    cols = colmask.clamp_min(0) + outcomes.gather(
        1, torch.stack([first, random, policy.pick], 1)
    )
    answers = policy.action.gather(1, cols)
    q = r.forecast[row[:, None], cols]
    error = answers ^ actual[:, None]
    match = (error == 0).long()
    hits = len(modes) - (error & 1) - (error >> 1)
    gross = 32 * hits if len(modes) == 1 else 8 * hits + 16 * match
    net = gross - (cols > 0).long()
    brier = (
        (q - torch.nn.functional.one_hot(actual, r.forecast.size(-1))[:, None])
        .square()
        .sum(-1)
    )
    conf = q.gather(-1, answers[:, :, None]).squeeze(-1)
    old = error[:, :1]
    changed = old ^ error[:, 1:]

    def count(z):
        return (z & 1) + (z >> 1)

    return {
        "answerChanges": (changed > 0).long(),
        "bitGain": count(changed & old),
        "bitLoss": count(changed & error[:, 1:]),
        "hits": hits,
        "pairs": match,
        "net32": net,
        "brier": brier,
        "confidence": conf,
        "actions": policy.pick,
        "gain": (match[:, 1:] > match[:, :1]).long(),
        "loss": (match[:, 1:] < match[:, :1]).long(),
        "code": r.code,
    }


def conditional(r, policy, b, ids, shown):
    """Scoring only. Integrate over latent state and all audit replies after planning."""
    truth = b.matrix[ids, :, shown, :]
    prob = b.prob[ids]
    perfect = truth.gather(2, policy.action[:, :, None]).squeeze(-1)
    if truth.size(-1) == 4:
        wrong = truth.flip(-1).gather(2, policy.action[:, :, None]).squeeze(-1)
        bit = (1 + perfect - wrong) / 2
    else:
        bit = perfect
    gross = (perfect + bit) / 2
    brier = 1 + (r.forecast.square() - 2 * r.forecast * truth).sum(-1)

    def expected(x):
        probes = (prob[:, 1:] * x[:, 1:]).view(-1, 3, 2).sum(-1)
        chosen = torch.cat([x[:, :1], probes], 1).gather(1, policy.pick[:, None])
        return torch.cat([x[:, :1], probes.mean(1, keepdim=True), chosen], 1)

    cost = torch.stack(
        [
            torch.zeros_like(policy.pick),
            torch.ones_like(policy.pick),
            (policy.pick > 0).long(),
        ],
        1,
    )
    return {
        "expectedBit": expected(bit),
        "expectedPair": expected(perfect),
        "expectedBrier": expected(brier),
        "expectedNet": expected(gross) - cost.double() / 32,
    }


def restore(net, coeff, raw, log, modes, ids):
    def snapshot(entry):
        b = u.bank(entry, coeff["rate"], modes)
        d = u.feature(raw, b, modes, ids)
        theta = coeff[u.kind(modes) + "early"]
        z = c.write(d, theta)
        prefix = c.layout(d.cue, z, "early")
        state = cache.prepare(net, prefix)
        score = u.scores(net, d, theta, "early")
        r = decode(b, ids, score.argmax(-1))
        q = plan(r, modes)
        return {
            "write": z,
            "state": state.state,
            "tail": state.tail,
            "score": score,
            "code": r.code,
            "forecast": r.forecast,
            "choice": q.pick,
            "branches": q.action,
        }

    def toggle(entry):
        ref = entry.c.clone()
        ref[0, 1] ^= 1
        return entry._replace(c=ref)

    fixed = toggle(log)
    undo = toggle(fixed)
    redo = toggle(undo)
    a, b, back, again = map(snapshot, (log, fixed, undo, redo))
    counts = {"target": int((ids == 0).sum()), "unrelated": int((ids != 0).sum())}
    for field, x in a.items():
        require(
            torch.equal(x, back[field]) and torch.equal(b[field], again[field]),
            "Undo/redo",
        )
        diff = (x != b[field]).reshape(len(ids), -1).any(1)
        require(not diff[ids != 0].any(), "Cross talk")
        counts[field] = int(diff.sum())
    return counts


def summary(m):
    out = {k: v.sum(0).tolist() for k, v in m.items() if k not in ("code", "actions")}
    out["action"] = m["actions"].bincount(minlength=4).tolist()
    return out


def join(items):
    return {k: torch.cat([row[k] for row in items]) for k in items[0]}


def subtotal(group, key):
    return torch.zeros(int(group.max()) + 1, dtype=key.dtype).scatter_add_(
        0, group, key
    )


def tabulate(rows, reference, group):
    z = summary(rows)
    a = rows["pairs"][:, 2]
    b = reference["pairs"][:, 2]
    z["codeDifference"] = int((rows["code"] != reference["code"]).sum())
    z["fixed"] = int((b > a).sum())
    z["lost"] = int((b < a).sum())
    z["netFixed"] = int((reference["hits"][:, 2] - rows["hits"][:, 2]).sum())
    for k in ["hits", "pairs"]:
        by_tool = subtotal(group, reference[k][:, 2] - rows[k][:, 2])
        z["without" + k] = int(by_tool.sum() - by_tool.max())
        z["byTool" + k] = by_tool.tolist()
    return z


def strata(rows, side):
    z = {}
    for key, g in side.items():
        if key == "tool":
            continue
        z[key] = {}
        for i in g.unique().tolist():
            mask = g == i
            z[key][str(i)] = summary(
                {k: v[mask] for k, v in rows.items() if not k.startswith("expected")}
            )
    return z


@torch.no_grad()
def report(file):
    weights = json.loads(Path(file).read_text())
    require(set(map(int, weights)) == set(u.SEEDS), "Model count")
    rows = {k: defaultdict(list) for k in ("single", "joint")}
    features = {k: [] for k in rows}
    checks = {k: Counter() for k in rows}
    rates = []
    for j, seed in enumerate(u.SEEDS[:-1]):
        net = w.fit.network(seed)
        coeff = w.fit.load(weights[str(seed)])
        rates.append(coeff["rate"].tolist())
        for i, name, v, log, target in u.source(seed, 6, 8):
            ids = v.tools
            for modes in p.REQUESTS:
                kind = u.kind(modes)
                raw = c.features(net, v.x, coeff)
                alternatives_for_row = alternatives(net, coeff, raw, log, modes, ids)
                plans = {key: plan(r, modes) for key, r in alternatives_for_row.items()}
                checks[kind].update(restore(net, coeff, raw, log, modes, ids))
                truth = label(v, target, modes)
                oracle = u.bank(log, u.CONTEXT, modes)
                shown = c.cw.setting(v.displayed)
                for key, r in alternatives_for_row.items():
                    result = metrics(r, plans[key], ids, target, truth, modes)
                    result.update(conditional(r, plans[key], oracle, ids, shown))
                    rows[kind][key].append(result)

                def mark(value, ids=ids):
                    return torch.full_like(ids, value)

                features[kind].append(
                    {
                        "tool": j * 64 + (i - 6) * 8 + ids,
                        "seed": mark(seed),
                        "mode": mark(modes[0] if len(modes) == 1 else 2),
                        "far": mark(int(name == "far")),
                        "edit": v.correction,
                        "order": v.order,
                        "strength": v.strength,
                        "prior": log.context[ids],
                        "real": target.changed[ids],
                        "onset": target.onset[ids],
                        "time": target.time[ids],
                        "direction": target.final[ids],
                        "relation": target.reply[ids, 0] * 2 + target.reply[ids, 1],
                        "query": c.cw.setting(v.displayed),
                    }
                )
    stats = {
        "rate": rates,
        "testTools": 256,
        "checks": dict(checks),
        "order": ["stop", "random", "selected"],
    }
    comparisons = {}
    for group, values in rows.items():
        joined = {k: join(v) for k, v in values.items()}
        side = join(features[group])
        ref = joined["early"]
        require(
            all(torch.equal(v, joined["exact"][k]) for k, v in ref.items()),
            "Exact scoring",
        )
        require(side["tool"].unique().numel() == 256, "Tool assignment")
        stats[group] = {
            "count": len(ref["pairs"]),
            "results": {k: tabulate(z, ref, side["tool"]) for k, z in joined.items()},
            "strata": {
                k: strata(joined[k], side)
                for k in (
                    "early",
                    "present",
                    "sign",
                    "minimum",
                    "neutral",
                    "known",
                    "certain",
                    "uncertain",
                )
            },
        }
    for key in rows["single"]:
        if key == "early":
            continue
        margins = []
        strict = []
        for scope, metric in [
            ("single", "hits"),
            ("joint", "hits"),
            ("joint", "pairs"),
        ]:
            record = stats[scope]["results"][key]
            margins.append(sum(record["byTool" + metric]))
            strict.append(record["without" + metric])
        comparisons[key] = {
            "lead": margins,
            "dropOne": strict,
            "passes": min(margins + strict) > 0,
        }
    stats["comparisons"] = comparisons
    controls = {
        "exact",
        "known",
        "knownFixed",
        "opposite",
        "oppositeFixed",
        "neutral",
        "neutralFixed",
        "uncertain",
        "certain",
    }
    stats["passesExceptExact"] = all(
        r["passes"] for k, r in comparisons.items() if k not in controls
    )
    stats["passes"] = stats["passesExceptExact"] and comparisons["exact"]["passes"]
    return stats


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            report(sys.argv[1]), sort_keys=True, allow_nan=False, separators=(",", ":")
        )
    )
