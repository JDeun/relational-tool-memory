"""PENNON. Seal every decision branch before applying the selected calibration."""

import json
import sys
from pathlib import Path
from typing import NamedTuple

import rtm_repair_memodaydory_coaster as co
import rtm_repair_memodaydory_mooring as m
import rtm_repair_memodaydory_pelorus as p
import torch
from rtm_repair_memodaydory_chock import cache, cw, law, sp, w
from rtm_repair_memodaydory_coaster import difference, require


class Plan(NamedTuple):
    action: torch.Tensor
    pick: torch.Tensor


def plan(y, prob, objective):
    require((y >= 0).all() and (y.sum(-1) - 1).abs().max() < 1e-9, "Predictive law")
    require(
        (prob[:, 1:].unflatten(1, (-1, 2)).sum(2) - 1).abs().max() < 1e-9, "Signals"
    )
    if objective == "single":
        action = m._best(y)
        value = y.gather(-1, action[:, :, None]).squeeze(2)
    else:
        action, value = m._terminal(y, objective)
    expected = (prob[:, 1:] * value[:, 1:]).reshape(len(y), -1, 2).sum(-1) - 1 / 32
    return Plan(action, m._best(torch.cat([value[:, :1], expected], 1)))


def select(policy, replies, choice=None):
    j = policy.pick if choice is None else choice
    # The unread sentinel is zero and does not depend on any reply.
    reply = torch.cat([torch.zeros_like(j[:, None]), replies], 1).gather(1, j[:, None])[
        :, 0
    ]
    col = (2 * j - 1).clamp_min(0) + reply
    return co.pick(policy.action, col)


def explicit(q, pi, t):
    k = 2 ** len(t)
    z = q.new_zeros(len(q), k)
    prefix = (
        ((t > 0).long() * (2 ** torch.arange(len(t) - 1, -1, -1))[:, None])
        .sum(0)
        .tolist()
    )
    for i in range(2 * k):
        for u in range(4):
            out = (prefix + [i % k])[u ^ (2 * (i // k))]
            z[:, out] += q[:, u] * pi[:, i]
    return z


def state(net, d, c, kind):
    name = kind + "internal"
    theta = c[name]
    z = p.write(d, theta, "internal")
    mem = p.ch.advance(net, d.memory, z)
    h = sp.differentiable(net, mem, d.read)
    raw = p.ch.response(d.base, d.read, h - d.read, theta)
    return z, mem, h, raw, torch.lerp(d.base, raw, c[name + "Alpha"])


def paths(net, c, e, mem, tools, log, table, kind):
    pi, prob = p.filter_log(log)
    n, k = prob[tools].shape
    rows = torch.arange(n).repeat_interleave(k)
    post = pi[tools].flatten(0, 1)
    d = p.design(e, mem, rows, post, table)
    z, after, h, raw, internal = state(net, d, c, kind)
    prefix = torch.cat([d.cue, z[:, None]], 1)
    tri = cache.prepare(net, prefix)
    exact = cache.finish(net, tri, d.read)
    full = net.layer(torch.cat([prefix, d.read[:, None]], 1), 0)[:, -1]
    name = kind + "internal"

    def mix(value):
        return torch.lerp(d.base, value, c[name + "Alpha"])

    def out(y):
        return mix(p.ch.response(d.base, d.read, y - d.read, c[name]))

    ref = prob[tools]
    models = {
        "internal": internal,
        "raw": raw,
        "full": out(full),
        "exact": out(exact),
        "direct": d.base,
        "bins": p.collapse(e.bins[rows], post, table),
        "channel": p.collapse(e.channel[rows], post, table),
        "factor": p.collapse(e.p[rows], p.split_posterior(post), table),
    }
    for key in p.HEADS[1:]:
        a = kind + key
        models[key] = torch.lerp(d.base, p.predict(net, d, c[a], key), c[a + "Alpha"])
    for key in ("removed", "reversed"):
        models[key] = mix(p.predict(net, d, c[name], key))
    error = max(
        difference(h, exact),
        difference(h, full),
        difference(internal, models["exact"]),
        difference(internal, models["full"]),
        difference(d.base, explicit(e.p[rows], post, table)),
        *(difference(x, y) for x, y in zip(after, tri, strict=True)),
    )
    bank = {key: (val.view(n, k, -1), ref) for key, val in models.items()}
    for key, (post2, prob2) in {
        "recent": p.filter_log(log, recent=True),
        "wrongRho": p.filter_log(log._replace(rho=1 - log.rho)),
        "wrongRate": p.filter_log(log, rate=1 / 4),
    }.items():
        base = p.collapse(e.p[rows], post2[tools].flatten(0, 1), table)
        bank[key] = (base.view(n, k, -1), prob2[tools])
    return bank, error


def amend(log, tool, modes):
    s = log.s.clone()
    if 0 in modes:
        s[tool, 1, modes.index(0)] ^= 1
    return log._replace(s=s)


def restore(net, c, e, mem, tools, log, table, kind, modes, tool):
    def read(entry):
        pi, _ = p.filter_log(entry)
        a = pi[tools, 0]
        d = p.design(e, mem, torch.arange(len(tools)), a, table)
        z, memory, h, _, y = state(net, d, c, kind)
        action = m._best(y) if kind == "single" else m._terminal(y, "balanced")[0]
        return {
            "posterior": a,
            "write": z,
            "tail": memory.tail,
            "state": memory.state,
            "hidden": h,
            "distribution": y,
            "action": action,
        }

    x = log
    versions = []
    for _ in range(4):
        versions.append(read(x))
        x = amend(x, tool, modes)
    original, edit, undo, redo = versions
    scope = (tools == tool) & (0 in modes)
    result = {}
    for key, a in original.items():
        b = edit[key]
        require(torch.equal(a, undo[key]) and torch.equal(b, redo[key]), "Undo/redo")
        mask = (a != b).reshape(len(tools), -1).any(1)
        require(not mask[~scope].any(), "Unrelated history")
        result[key] = int(mask.sum())
    result["affected"] = int(scope.sum())
    result["checked"] = len(tools)
    return result


def build(net, c, x, tools, log, modes, tool):
    kind = "single" if len(modes) == 1 else "joint"
    table = p.first(modes)
    e = p.inputs(net, x, c)
    mem = w.fit.ff.stream(net, e.cue)
    laws, error = paths(net, c, e, mem, tools, log, table, kind)
    plans = {}
    for objective in ("single",) if kind == "single" else m.CRITERIA:
        policies = {k: plan(y, prob, objective) for k, (y, prob) in laws.items()}
        main = policies["internal"]
        for k in ("full", "exact"):
            require(
                all(torch.equal(a, b) for a, b in zip(main, policies[k], strict=True)),
                "Discrete replay",
            )
        plans[objective] = policies
    return plans, error, restore(net, c, e, mem, tools, log, table, kind, modes, tool)


def correct(action, target, objective):
    if objective == "single":
        return (action == target)[:, None]
    return co.bits(action) == co.bits(target)


def score(ok, pick, objective):
    hits = int(ok.sum())
    pair = int(ok.all(1).sum())
    utility = {
        "single": 32 * hits,
        "H": 16 * hits,
        "J": 32 * pair,
        "balanced": 8 * hits + 16 * pair,
    }[objective]
    checks = int((pick > 0).sum())
    return {
        "n": len(ok),
        "hits": hits,
        "pairs": pair,
        "checks": checks,
        "net32": utility - checks,
        **{f"choose{i}": int((pick == i).sum()) for i in range(4)},
    }


def groups(v, env, rho, modes, log):
    tools = v.tools
    diff = env.states[:, 1:] ^ env.states[:, :-1]
    noise = env.u[:, 3, list(modes)]
    fields = {
        "tool": tools,
        "edit": v.correction,
        "word": torch.arange(len(tools)) % 2,
        "order": v.order,
        "setting": cw.setting(v.forced),
        "distance": v.gap,
        "G": env.states[tools, 3, 0],
        "currentU": noise[tools].sum(1),
        "currentV": (noise if rho else env.v[:, 3, list(modes)])[tools].sum(1),
        "currentW": env.w[tools],
        "earlierG": diff[tools, :2, 0].sum(1),
        "recentG": diff[tools, 2, 0],
        "signal": log.s[tools, -1].sum(1),
    }
    for i in modes:
        fields[f"R{i}"] = env.states[tools, 3, 1 + i]
        fields[f"earlierR{i}"] = diff[tools, :2, i + 1].sum(1)
        fields[f"recentR{i}"] = diff[tools, 2, i + 1]
    return {
        key + str(int(z)): values == z
        for key, values in fields.items()
        for z in values.unique()
    }


def assess(policies, replies, target, tools, subsets, objective):
    truth = {
        k: correct(select(v, replies), target, objective) for k, v in policies.items()
    }
    ref = truth["internal"]
    out = {}
    for key, policy in policies.items():
        ok = truth[key]
        fixed = {}
        for i in range(replies.size(1) + 1):
            choice = torch.full_like(policy.pick, i)
            ans = select(policy, replies, choice)
            fixed[str(i)] = score(correct(ans, target, objective), choice, objective)
        stable = (policy.action == policy.action[:, :1]).all(1)
        accepted = ok[stable]
        item = {
            "chosen": score(ok, policy.pick, objective),
            "fixed": fixed,
            "hold": {
                "accepted": int(stable.sum()),
                "hits": int(accepted.sum()),
                "pairs": int(accepted.all(1).sum()),
                "pending": int((~stable).sum()),
            },
            "vs": co.transition(ref, ok, tools),
        }
        item["perMode"] = [
            {
                "hits": int(x.sum()),
                "fixed": int((a & ~x).sum()),
                "lost": int((x & ~a).sum()),
            }
            for x, a in zip(ok.T, ref.T, strict=True)
        ]
        if objective in ("single", "balanced"):
            metrics = torch.stack(
                [
                    torch.ones_like(tools),
                    ok.sum(1),
                    ok.all(1).long(),
                    (ref & ~ok).sum(1),
                    (~ref & ok).sum(1),
                    (ref.all(1) & ~ok.all(1)).long(),
                    (~ref.all(1) & ok.all(1)).long(),
                    (policy.pick > 0).long(),
                ],
                1,
            )
            item["groups"] = dict(
                zip(
                    subsets,
                    (torch.stack(list(subsets.values())).long() @ metrics).tolist(),
                    strict=True,
                )
            )
        if key in ("direct", "internal"):
            other = policies["direct" if key == "internal" else "internal"]
            switched = correct(select(policy, replies, other.pick), target, objective)
            item["otherChoice"] = score(switched, other.pick, objective)
            item["differentChoice"] = int((policy.pick != other.pick).sum())
        out[key] = item
    return out


def panel(net, c, env, v, rho, tool):
    result = {}
    for modes in p.REQUESTS:
        log, replies = p.observe(env, modes, rho)
        plans, error, restored = build(net, c, v.x, v.tools, log, modes, tool)
        # Only now does the scorer receive the actual response and target.
        if rho:
            require(
                torch.equal(
                    log.s[:, :3] ^ log.c, env.states[:, :3, 1:][:, :, list(modes)]
                ),
                "Shared cancellation",
            )
            require(
                torch.equal(
                    log.s[:, 3] ^ replies[:, :-1], env.states[:, 3, 1:][:, list(modes)]
                ),
                "Current cancellation",
            )
        y = p.target(env, v, modes)
        group = groups(v, env, rho, modes, log)
        rows = {
            obj: assess(f, replies[v.tools], y, v.tools, group, obj)
            for obj, f in plans.items()
        }
        name = "joint" if len(modes) > 1 else "solo" + str(modes[0])
        result[name] = {"rows": rows, "maxError": error, "history": restored}
    return result


def aggregate(parts):
    keys = parts[0].keys()
    out = {}
    for key in keys:
        items = [row[key] for row in parts]
        solo = [a["vs"]["individual"] for a in items]
        pairs = [a["vs"]["pair"] for a in items]
        row = {
            "chosen": co.add([a["chosen"] for a in items]),
            "hold": co.add([a["hold"] for a in items]),
            "fixed": {
                k: co.add([a["fixed"][k] for a in items]) for k in items[0]["fixed"]
            },
            "individual": co.add(solo),
            "pair": co.add(pairs),
            "everyIndividual": all(
                min(t["delta"], t["minDropTool"], t["minDropSituation"]) > 0
                for t in solo
            ),
            "everyPair": all(t["delta"] > 0 for t in pairs),
        }
        if "otherChoice" in items[0]:
            row["otherChoice"] = co.add([a["otherChoice"] for a in items])
            row["differentChoice"] = sum(a["differentChoice"] for a in items)
        out[key] = row
    return out


def summary(panels):
    solo = aggregate(
        [panel[key]["rows"]["single"] for panel in panels for key in ("solo0", "solo1")]
    )
    joint = {
        obj: aggregate([panel["joint"]["rows"][obj] for panel in panels])
        for obj in m.CRITERIA
    }
    joint0 = joint["balanced"]
    wins = [
        k
        for k, a in solo.items()
        if a["everyIndividual"]
        and joint0[k]["everyIndividual"]
        and joint0[k]["everyPair"]
    ]
    paths = set(solo) - {"internal"}
    return {
        "single": solo,
        **joint,
        "winsEveryPanel": wins,
        "passes": set(wins) == paths,
        "passesExceptReplays": set(wins) >= (paths - {"full", "exact"}),
        "maxError": max(a["maxError"] for panel in panels for a in panel.values()),
        "history": {
            k: co.add([panel[k]["history"] for panel in panels]) for k in panels[0]
        },
    }


@torch.no_grad()
def report(file):
    parameters = json.loads(Path(file).read_text())
    by_seed = {}
    for i, seed in enumerate(p.SEEDS[:-1]):
        net = w.fit.network(seed)
        c = w.fit.load(parameters[str(seed)])
        env = p.world(seed, 1)
        scenes = law.scene(seed, 1, ordinary=True)
        panels = {
            k + str(rho): panel(net, c, env, scenes[k], rho, i)
            for k in p.PANELS
            for rho in (0, 1)
        }
        by_seed[seed] = {
            "panels": panels,
            "alpha": {k: float(v) for k, v in c.items() if k.endswith("Alpha")},
        }
    return {
        "bySeed": by_seed,
        "total": summary(
            [v for row in by_seed.values() for v in row["panels"].values()]
        ),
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
        "note": "Drop-test totals sum per-stratum minima. Gates require strict results in each stratum.",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            report(sys.argv[1]), sort_keys=True, allow_nan=False, separators=(",", ":")
        )
    )
