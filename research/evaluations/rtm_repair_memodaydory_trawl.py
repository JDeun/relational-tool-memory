"""TRAWL. Observe setting 11 only after plans have been computed for all replies."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_chock as ch
import rtm_repair_memodaydory_coaster as co
import rtm_repair_memodaydory_mooring as m
import torch
from rtm_repair_memodaydory_chock import cache, cw, law, sp, w
from rtm_repair_memodaydory_coaster import difference, require


def shift(old, mass, src, dst):
    """The sufficient scalar for an edit restricted to input 11."""
    out = old.clone()
    out.scatter_add_(1, src[:, None], -mass[:, None])
    out.scatter_add_(1, dst[:, None], mass[:, None])
    return out


def normalize(theta, key, net, d, kind):
    name = kind + key
    return torch.lerp(
        d.base, ch.predict(net, d, theta[name], key), theta[name + "Alpha"]
    )


def all_paths(net, e, mem, c, forms, kind):
    n, count = forms.shape[:2]
    rows = torch.arange(n).repeat_interleave(count)
    d = ch.design(e, mem, forms.flatten(0, 1), rows)
    controls = {
        key: normalize(c, key, net, d, kind) for key in ch.HEADS if key != "internal"
    }
    name = kind + "internal"
    theta, alpha = c[name], c[name + "Alpha"]
    for k in ("removed", "reversed"):
        controls[k] = torch.lerp(d.base, ch.predict(net, d, theta, k), alpha)
    z = ch.write(d, theta)
    after = ch.advance(net, d.memory, z)
    direct = cache.prepare(net, torch.cat((d.cue, z[:, None]), 1))
    h = sp.differentiable(net, after, d.read)
    exact = cache.finish(net, direct, d.read)
    full = net.layer(torch.cat((d.cue, z[:, None], d.read[:, None]), 1), 0)[:, -1]

    def apply(y):
        return ch.response(d.base, d.read, y - d.read, theta)

    controls["uncalibrated"] = apply(h)
    controls["internal"] = torch.lerp(d.base, apply(h), alpha)
    controls["exact"] = torch.lerp(d.base, apply(exact), alpha)
    controls["full"] = torch.lerp(d.base, apply(full), alpha)
    controls["transport"] = d.base
    ref = rows * count
    controls["shift"] = shift(d.base[ref], d.mass[:, 3], d.index[ref, 3], d.index[:, 3])
    for k, v in (
        ("bins", e.bins),
        ("channel", e.channel),
        ("product", law.law.independent(e.p)),
    ):
        controls[k] = ch.project(v[rows], d.index, count)
    err = max(
        difference(h, exact),
        difference(h, full),
        difference(controls["internal"], controls["full"]),
        difference(controls["internal"], controls["exact"]),
        difference(controls["shift"], d.base),
        *(difference(a, b) for a, b in zip(direct, after, strict=True)),
    )
    return {k: t.view(n, count, count) for k, t in controls.items()}, err


def single_plans(dist):
    """One observed table at a time, including all counterfactual replies."""
    require(dist.ndim == 3 and dist.shape[1:] == (2, 2), "Single request required")
    require(
        bool((dist >= -1e-12).all() and (dist.sum(2) - 1).abs().max() <= 1e-9),
        "Probability",
    )
    before = dist.mean(1)
    initial = (before[:, 1] > 0.5 + m.TOL)[:, None].expand(-1, 2)
    final = dist[:, :, 1] > 0.5 + m.TOL
    ask = dist.amax(2).mean(1) - before.amax(1) > m.COST + m.TOL
    return {
        "none": initial,
        "both": final,
        "adaptive": torch.where(ask[:, None], final, initial),
        "check": ask,
        "pre": final[:, 0].long().masked_fill(final[:, 0] != final[:, 1], -1),
    }


def compare_plans(single, joint):
    for a, b in (("internal", "exact"), ("internal", "full"), ("transport", "shift")):
        for x in single:
            for k, v in x[a].items():
                require(torch.equal(v, x[b][k]), "Single plan mismatch")
        for criterion in m.CRITERIA:
            for k in m.POLICIES:
                for x, y in zip(
                    joint[a][criterion][k], joint[b][criterion][k], strict=True
                ):
                    require(torch.equal(x, y), "Joint plan mismatch")


def single_branch(net, c, e, mem, tools, one_column):
    forms = ch.layouts(ch.single(one_column))[tools]
    dist, err = all_paths(net, e, mem, c, forms, "single")
    return dist, {k: single_plans(x) for k, x in dist.items()}, err


def form_plans(net, c, e, mem, tools, original):
    solo = [
        single_branch(net, c, e, mem, tools, ch.column(original, i)) for i in (0, 1)
    ]
    tables = ch.layouts(w.first_three(original))[tools]
    dist, err = all_paths(net, e, mem, c, tables, "joint")
    joint = {k: {j: m.plans(x, j) for j in m.CRITERIA} for k, x in dist.items()}
    singles = [x[1] for x in solo]
    compare_plans(singles, joint)
    return [x[0] for x in solo], singles, dist, joint, max(err, solo[0][2], solo[1][2])


def snapshot(net, c, e, mem, t, rows, kind):
    d = ch.design(e, mem, t, rows)
    name = kind + "internal"
    theta = c[name]
    z = ch.write(d, theta)
    cache2 = ch.advance(net, d.memory, z)
    h = sp.differentiable(net, cache2, d.read)
    p = torch.lerp(
        d.base, ch.response(d.base, d.read, h - d.read, theta), c[name + "Alpha"]
    )
    return {
        "write": z,
        "state": cache2.state,
        "history": cache2.tail,
        "read": h,
        "probs": p,
    }


def restoration(seed, net, c, e, mem, tools, table, stage):
    """16 single-record corrections batched, each from the same initial state."""
    versions = table.expand(16, -1, -1, -1).clone()
    ids = torch.arange(16)
    mode = ids % 2
    tool = ids // 2
    for j in (0, 1):
        src = w.fit.source(seed, 1, change=(j == 0, j == 1))
        revised = ch.single(ch.column(src.measured, j))
        require(torch.equal(revised, src.truth[:, j]), "Intervention")
        versions[ids[j::2], tool[j::2], j] = revised
    require(
        torch.equal(
            (versions != table).sum((1, 2, 3)), torch.ones(16, dtype=torch.long)
        ),
        "One edit",
    )
    baseline = table[tools].repeat(16, 1, 1)
    changed = versions[:, tools].flatten(0, 1)
    rows = torch.arange(len(tools)).repeat(16)
    affected = tools[rows] == tool.repeat_interleave(len(tools))
    bit = mode.repeat_interleave(len(tools))
    totals = {"trials": 16}
    err = 0.0
    for k in (0, 1, 2):
        kind = "single" if k < 2 else "joint"
        keep = affected & (bit == k) if k < 2 else affected

        def run(t, k=k, kind=kind):
            return snapshot(net, c, e, mem, t[:, k] if k < 2 else t, rows, kind)

        a = run(baseline)
        b = run(changed)
        counts = {}
        for key in a:
            require(
                torch.equal(a[key][~keep], b[key][~keep]), "Unrelated state changed"
            )
            counts[key] = int((a[key] != b[key]).flatten(1).any(1).sum())
        for ref, replay in ((a, run(baseline)), (b, run(changed))):
            require(
                all(torch.equal(ref[t], replay[t]) for t in ref),
                "Failed exact undo or redo",
            )
        for t, out in ((baseline, a), (changed, b)):
            reply = (t[:, k, 3] > 0).long() if k < 2 else cw.setting(t[:, :, 3])
            expected = stage[k][rows, reply]
            err = max(err, difference(expected, out["probs"]))
            if k < 2:
                require(
                    torch.equal(
                        out["probs"][:, 1] > 0.5 + m.TOL, expected[:, 1] > 0.5 + m.TOL
                    ),
                    "Single replay",
                )
            else:
                for j in m.CRITERIA:
                    require(
                        torch.equal(
                            m._terminal(out["probs"], j)[0], m._terminal(expected, j)[0]
                        ),
                        "Joint replay",
                    )
        if k < 2:
            counts["own"] = int(
                (
                    (a["probs"][:, 1] > 0.5 + m.TOL) != (b["probs"][:, 1] > 0.5 + m.TOL)
                ).sum()
            )
        else:
            for j in m.CRITERIA:
                change = co.bits(m._terminal(a["probs"], j)[0]) != co.bits(
                    m._terminal(b["probs"], j)[0]
                )
                own = change.gather(1, bit[:, None]).flatten()
                other = change.gather(1, 1 - bit[:, None]).flatten()
                counts[j + "Own"] = int(own.sum())
                counts[j + "Other"] = int(other.sum())
                counts[j + "OtherOnly"] = int((other & ~own).sum())
        totals[("first", "second", "joint")[k]] = counts
    return totals, err


def pre(answer, truth, correct):
    pending = answer < 0
    early = answer == truth
    require(torch.equal(early, correct & ~pending), "Consensus conflict")
    return {
        "pending": int(pending.sum()),
        "before": int(early.sum()),
        "beforePairs": int(early.all(1).sum()),
        "resolvedRight": int((pending & correct).sum()),
        "resolvedWrong": int((pending & ~correct).sum()),
    }


def summarize_segments(correct, groups):
    return {
        k: {
            "rows": int(ix.sum()),
            "hits": int(correct[ix].sum()),
            "pairs": int(correct[ix].all(1).sum()),
        }
        for k, ix in groups.items()
    }


def comparison(ours, other, tools):
    return {k: co.transition(ours[k], other[k], tools) for k in ours}


def assess(seed, net, c, v, hist, src):
    tools = v.tools
    e = ch.inputs(net, v.x, tools, hist, c)
    mem = w.fit.ff.stream(net, e.cue)
    before = [x.clone() for x in (e.p, e.cue, *mem)]
    left, solo, dist, joint, err = form_plans(net, c, e, mem, tools, src.original)
    # Plan construction is complete; the held-out replies can now select branches.
    t = torch.stack([ch.single(ch.column(src.measured, i)) for i in (0, 1)], 1)
    require(torch.equal(t, src.truth), "Probe mismatch")
    y = cw.target(v.forced, src.truth[tools]) > 0
    branches = (t[tools, :, 3] > 0).long()
    reply = cw.setting(t[tools, :, 3])
    groups = co.groups(v, t[tools])
    n = len(tools)
    rows = {}
    scores = {}
    for key in dist:
        actions = {}
        costs = {}
        which = [x[key] for x in solo]
        for policy in ("none", "both", "adaptive"):
            chosen = torch.stack(
                [co.pick(which[i][policy], branches[:, i]) for i in (0, 1)], 1
            )
            costs[policy] = (
                torch.full((n,), 2 * int(policy == "both"), dtype=torch.long)
                if policy != "adaptive"
                else sum(x["check"].long() for x in which)
            )
            actions[policy] = chosen == y
        withheld = torch.stack([x["pre"] for x in which], 1)
        prob = torch.stack(
            [co.pick(left[i][key], branches[:, i])[:, 1] for i in (0, 1)], 1
        )
        strong = actions["both"]
        row = {
            "single": {p: co.score(a, costs[p], "H") for p, a in actions.items()},
            "singlePre": pre(withheld, y, strong),
            "singleChange": co.transition(strong, actions["none"], tools),
            "singleGroups": summarize_segments(strong, groups),
        }
        final = co.pick(dist[key], reply)
        marg = torch.stack((final[:, 2] + final[:, 3], final[:, 1] + final[:, 3]), 1)
        gap = (prob - marg).abs()
        row["gap"] = {
            "sum": float(gap.sum()),
            "count": int((gap > 1e-9).sum()),
            "bits": gap.numel(),
        }
        scores[key] = {"single": strong, "singleEarly": withheld == y}
        for criterion in m.CRITERIA:
            paths = joint[key][criterion]
            plans = {}
            outcome = {}
            for policy in m.POLICIES:
                plan = paths[policy]
                correct = co.bits(co.pick(plan.action, reply)) == y
                checks = co.bits(co.pick(plan.mask, reply)).sum(1)
                plans[policy] = co.score(correct, checks, criterion)
                outcome[policy] = correct
            row[criterion] = plans
            if criterion == "H":
                row["gap"]["actions"] = int((outcome["both"] != strong).sum())
            if criterion == "balanced":
                a = outcome["both"]
                abstain = m.consensus(paths["both"])
                row.update(
                    jointPre=pre(abstain, y, a),
                    jointChange=co.transition(a, outcome["none"], tools),
                    jointGroups=summarize_segments(a, groups),
                )
                scores[key].update(joint=a, jointEarly=abstain == y)
        rows[key] = row
    for key, item in rows.items():
        item["vsInternal"] = comparison(scores["internal"], scores[key], tools)
    stage = [x["internal"] for x in (*left, dist)]
    recovered, maxerr = restoration(seed, net, c, e, mem, tools, t, stage)
    require(
        all(
            torch.equal(u, vv) for u, vv in zip(before, (e.p, e.cue, *mem), strict=True)
        ),
        "Input changed",
    )
    return {"paths": rows, "restore": recovered, "error": max(err, maxerr)}


def strict(changes):
    return (
        all(
            changes[k]["individual"][j] > 0
            for k in ("single", "joint")
            for j in ("delta", "minDropSituation", "minDropTool")
        )
        and changes["joint"]["pair"]["delta"] > 0
    )


def combine(first):
    if isinstance(first[0], dict):
        return {
            k: combine([x[k] for x in first])
            for k in first[0]
            if k not in ("minDropTool", "minDropSituation")
        }
    return sum(first)


def summarize(rows):
    stats = combine([a["paths"] for a in rows])
    for key, row in stats.items():
        row["wins"] = sum(strict(r["paths"][key]["vsInternal"]) for r in rows)
    opponents = set(stats) - {"internal"}
    distinct = opponents - {"exact", "full"}

    def passed(others):
        return all(stats[k]["wins"] == len(rows) for k in others)

    return {
        "paths": stats,
        "maxError": max(r["error"] for r in rows),
        "restore": combine([r["restore"] for r in rows]),
        "strict": passed(opponents),
        "excludingExact": passed(distinct),
    }


@torch.no_grad()
def report(path):
    model = json.loads(Path(path).read_text())
    results = {}
    for seed in ch.SEEDS[:-1]:
        c = w.fit.load(model[str(seed)])
        net = w.fit.network(seed)
        src = w.fit.source(seed, 1)
        scenes = law.scene(seed, 1, ordinary=True)
        histories = law.evidence(seed, 1)
        results[seed] = {
            k: assess(seed, net, c, scenes[k], histories[k][:, :4], src)
            for k in law.PANELS
        }
    return {
        "bySeed": results,
        "total": summarize([row for seed in results.values() for row in seed.values()]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
