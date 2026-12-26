"""COASTER. Paired choices and interventions on held-out synthetic tools."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_mooring as m
import rtm_repair_memodaydory_windrose as w
import torch
from rtm_repair_memodaydory_deckread import cache, cw, law, sp


def require(value, reason):
    if not value:
        raise ArithmeticError(reason)


def difference(a, b):
    v = float((a - b).abs().max())
    require(v <= 1e-9, "Realization mismatch")
    return v


def distributions(net, e, c):
    d = w.design(net, e)
    p = d.mass
    q = {}
    for k in w.HEADS:
        pred = w.predict(net, d, c[k], k)
        q[k] = torch.lerp(p, pred, c[k + "Alpha"])
        if k == "internal":
            q["uncalibrated"] = pred
    for k in ("removed", "reversed"):
        q[k] = torch.lerp(p, w.predict(net, d, c["internal"], k), c["internalAlpha"])
    q.update(
        transport=p,
        bins=w.repeat(e.bins),
        channel=w.repeat(e.channel),
        product=w.repeat(law.law.independent(e.p)),
    )
    weights = c["internal"]
    z = sp.slot(w.raw(p, d.code), weights)
    h = net.layer(torch.cat((w.repeat(e.cue), z[:, None]), 1), 0)[:, -1]
    separate = cache.Cache(*(w.repeat(x) for x in cache.prepare(net, e.cue)))
    direct = cache.finish(net, separate, z)

    def apply(a):
        return torch.lerp(p, w.latent(p, z, a - z, weights), c["internalAlpha"])

    q["exact"] = apply(direct)
    reference = apply(h)
    error = max(
        difference(h, direct),
        difference(reference, q["internal"]),
        difference(reference, q["exact"]),
    )
    q["internal"] = reference
    dist = {k: w.push(v, d.index).view(-1, 4, 4) for k, v in q.items()}
    bank = [e.tables, z.view(-1, 4, 8), h.view(-1, 4, 8), reference.view(-1, 4, 4)]
    return q, dist, bank, error


def bits(a):
    return ((a[..., None] >> a.new_tensor([1, 0])) & 1).bool()


def pick(bank, reply):
    return bank[torch.arange(len(reply)), reply]


def gain(correct, checks, criterion):
    hits = correct.sum(-1)
    pair = correct.all(-1).long()
    return {"H": 8 * hits, "J": 16 * pair, "balanced": 4 * hits + 8 * pair}[
        criterion
    ] - checks


def score(correct, checks, criterion):
    a, b = (~correct).sum(0).tolist()
    overlap = int((~correct).all(1).sum())
    pairs = int(correct.all(1).sum())
    require(pairs == len(correct) - a - b + overlap, "Pair count")
    return {
        "n": len(correct),
        "hits": int(correct.sum()),
        "pairs": pairs,
        "firstErrors": a,
        "secondErrors": b,
        "bothErrors": overlap,
        "checks": int(checks.sum()),
        "net16": int(gain(correct, checks, criterion).sum()),
    }


def transition(a, b, tools):
    # Compare the proposed action to a fixed comparator, within a single panel.
    def compare(x, y):
        delta = (x.long() - y.long()).reshape(len(tools), -1).sum(1)
        total = int(delta.sum())
        by_tool = torch.zeros(8, dtype=torch.long).scatter_add_(0, tools, delta)
        require(torch.equal(tools[::2], tools[1::2]), "Two wordings per situation")
        return {
            "fixed": int((x & ~y).sum()),
            "lost": int((y & ~x).sum()),
            "delta": total,
            "minDropSituation": total - int(delta.reshape(-1, 2).sum(1).max()),
            "minDropTool": total - int(by_tool.max()),
        }

    return {"individual": compare(a, b), "pair": compare(a.all(1), b.all(1))}


def before(plan, truth, correct):
    answer = m.consensus(plan)
    missing = answer < 0
    early = answer == truth
    require(torch.equal(early, correct & ~missing), "Abstention")
    return {
        "pending": int(missing.sum()),
        "before": int(early.sum()),
        "beforePairs": int(early.all(1).sum()),
        "resolvedRight": int((missing & correct).sum()),
        "resolvedWrong": int((missing & ~correct).sum()),
    }


def restore(seed, tools, table, bank, actions):
    # Activate one stored hypothesis by its observed ID. A retraction selects
    # a previous branch; this is a check of bank selection, not recomputation.
    def activate(t):
        reply = cw.setting(t[:, :, 3])[tools]
        result = [pick(x, reply) for x in bank] + [bits(pick(actions, reply))]
        require(torch.equal(result[0], t[tools]), "Wrong relation")
        return result

    base = activate(table)
    out = {"trials": 0, "slots": 0, "states": 0, "beliefs": 0, "own": 0, "other": 0}
    for mode in range(2):
        alt = w.fit.source(seed, 1, change=(mode == 0, mode == 1))
        revised = cw.infer(alt.measured)
        require(torch.equal(revised, alt.truth), "Probe inference")
        for tool in range(8):
            t = table.clone()
            t[tool, mode] = revised[tool, mode]
            require(int((t != table).sum()) == 1, "Single update")
            update = activate(t)
            out["trials"] += 1
            rows = tools == tool
            for a, b, x, y in zip(
                base, update, activate(table), activate(t), strict=True
            ):
                require(torch.equal(a, x) and torch.equal(b, y), "Undo or redo")
                require(torch.equal(a[~rows], b[~rows]), "Unrelated tool")
            for i, key in enumerate(("slots", "states", "beliefs"), 1):
                out[key] += int((base[i] != update[i]).any(1).sum())
            diff = base[-1] != update[-1]
            out["own"] += int(diff[:, mode].sum())
            out["other"] += int(diff[:, 1 - mode].sum())
    return out


def groups(v, t):
    a, b = t[:, 0], t[:, 1]
    unary = w.fit.unary(b)
    left = b[:, 2] > 0
    mask = {
        "xor": a[:, 3] < 0,
        "or": a[:, 3] > 0,
        "A": left & unary,
        "B": ~left & unary,
        "Aonly": left & ~unary,
        "Bonly": ~left & ~unary,
        "keep": v.correction == 0,
        "invert": v.correction == 1,
        "firstWording": torch.arange(len(t)) % 2 == 0,
        "secondWording": torch.arange(len(t)) % 2 == 1,
    }
    for j in range(4):
        mask[f"input{j:02b}"] = cw.setting(v.forced) == j
    return mask


def take(plan, i, n):
    return m.Plan(*(z[i * n : (i + 1) * n] for z in plan))


def assess(seed, net, c, src, tables, v, history):
    e = w.evidence(v.x, v.tools, history, tables, c)
    q, dist, bank, error = distributions(net, e, c)
    packed = torch.cat(list(dist.values()))
    plans = {k: m.plans(packed, k) for k in m.CRITERIA}
    n = len(v.x)

    def policy(key, k, p):
        return take(plans[k][p], list(dist).index(key), n)

    for k in m.CRITERIA:
        for p in m.POLICIES:
            for a, b in zip(
                policy("internal", k, p), policy("exact", k, p), strict=True
            ):
                require(torch.equal(a, b), "Direct expansion changed discrete policy")
    # All possible actions, including stop decisions, are fixed before this point.
    table = cw.infer(src.measured)
    require(torch.equal(table, src.truth), "Identification")
    reply = cw.setting(table[:, :, 3])[v.tools]
    truth = cw.target(v.forced, src.truth[v.tools]) > 0
    latent = cw.setting(v.forced)
    index = w.code(e.tables.flatten(0, 1))
    mask = groups(v, table[v.tools])
    results = {}
    trials = {}
    for key in dist:
        actions = {}
        for k in m.CRITERIA:
            summary = {}
            for p in m.POLICIES:
                plan = policy(key, k, p)
                correct = bits(pick(plan.action, reply)) == truth
                checks = bits(pick(plan.mask, reply)).sum(1)
                trials[key, k, p] = correct
                summary[p] = score(correct, checks, k)
            actions[k] = summary
        confirmed = policy(key, "balanced", "both")
        final = trials[key, "balanced", "both"]
        before_score = before(confirmed, truth, final)
        segmented = {
            j: score(final[rows], torch.full((int(rows.sum()),), 2), "balanced")
            for j, rows in mask.items()
        }
        changes = transition(final, trials[key, "balanced", "none"], v.tools)
        results[key] = {
            "policies": actions,
            "pre": before_score,
            "segments": segmented,
            "forcedBeforeToAfter": changes,
            "loss": float(w.loss(q[key], index, w.repeat(latent))),
        }
    ref = trials["internal", "balanced", "both"]
    old = policy("internal", "balanced", "both")
    pre = m.consensus(old) == truth
    for key, data in results.items():
        z = trials[key, "balanced", "both"]
        data["vsInternal"] = transition(ref, z, v.tools)
        data["preVsInternal"] = transition(
            pre, m.consensus(policy(key, "balanced", "both")) == truth, v.tools
        )
    return {
        "rows": results,
        "restore": restore(seed, v.tools, table, bank, old.action),
        "maxError": error,
    }


def add(items):
    return {k: sum(row[k] for row in items) for k in items[0]}


def strict(row, phase):
    t = row[phase]
    return (
        min(t["individual"][s] for s in ("delta", "minDropSituation", "minDropTool"))
        > 0
        and t["pair"]["delta"] > 0
    )


def summary(panels):
    keys = panels[0]["rows"]
    out = {}
    for key in keys:
        rows = [p["rows"][key] for p in panels]
        out[key] = {
            "pre": add([r["pre"] for r in rows]),
            "policies": {
                k: {p: add([r["policies"][k][p] for r in rows]) for p in m.POLICIES}
                for k in m.CRITERIA
            },
            "segments": {
                s: add([r["segments"][s] for r in rows]) for s in rows[0]["segments"]
            },
            "gains": {
                f: {
                    what: add(
                        [
                            {i: r[f][what][i] for i in ("fixed", "lost", "delta")}
                            for r in rows
                        ]
                    )
                    for what in ("individual", "pair")
                }
                for f in ("vsInternal", "preVsInternal", "forcedBeforeToAfter")
            },
            "passes": {
                f: sum(strict(r, f) for r in rows)
                for f in ("vsInternal", "preVsInternal")
            },
            "loss": sum(r["loss"] for r in rows) / len(rows),
        }
    main = out["internal"]["policies"]["balanced"]

    def wins(others):
        return all(
            out[key]["passes"][f] == len(panels)
            for key in others
            for f in ("vsInternal", "preVsInternal")
        )

    opponents = set(out) - {"internal"}
    cost = main["adaptive"]["net16"] > max(
        main["fixed"]["net16"],
        main["greedy"]["net16"],
        *(out[j]["policies"]["balanced"]["adaptive"]["net16"] for j in opponents),
    )
    return {
        "models": out,
        "allStrict": wins(opponents),
        "excludingExact": wins(opponents - {"exact"}),
        "netBetter": cost,
        "restore": add([p["restore"] for p in panels]),
        "maxError": max(p["maxError"] for p in panels),
    }


@torch.no_grad()
def report(file):
    parameters = json.loads(Path(file).read_text())
    results = {}
    for seed in w.SEEDS[:-1]:
        net = w.fit.network(seed)
        c = w.fit.load(parameters[str(seed)])
        src = w.fit.source(seed, 1)
        tables = w.hypotheses(w.first_three(src.original))
        scenes = law.scene(seed, 1, ordinary=True)
        history = law.evidence(seed, 1)
        panels = {
            k: assess(seed, net, c, src, tables, scenes[k], history[k][:, :4])
            for k in law.PANELS
        }
        calibration = {}
        for k in w.HEADS:
            losses = c[k + "Losses"]
            calibration[k] = {
                "alpha": float(c[k + "Alpha"]),
                "base": float(losses[0]),
                "chosen": float(losses.min()),
                "raw": float(losses[-1]),
            }
        results[seed] = {"panels": panels, "calibration": calibration}
    return {
        "bySeed": results,
        "total": summary([p for r in results.values() for p in r["panels"].values()]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
