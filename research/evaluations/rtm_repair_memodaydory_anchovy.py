"""ANCHOVY. Query the committed memory before consuming a new observation.

The predictor reads only the two column energies of a selected head. It never
uses future axes. Its cost is an additional state read, even when it is exact.
"""

import json
import math

import rtm_repair_memodaydory_sunfish as u
import torch

c, s, y, o = u.c, u.s, u.y, u.o
DT = o.DT
COEFF = (16, 3, 7, 3)
MODES = ("before", "after", "direct", "off", "reversed", "expanded")


def audit(masters):
    plans = [{role: key + j for j, role in enumerate(u.ROLES)} for key in masters]
    seeds = [k for plan in plans for k in plan.values()]
    if len(set(seeds)) != len(seeds) or not all(2108001 <= k < 2109000 for k in seeds):
        raise ValueError("seed collision or range")
    return plans


class Device(u.Event):
    def finish(self, a, b):
        if not (a.abs() == 1).all() or not (b.abs() == 1).all():
            raise ValueError("missing action")
        z = self.replies[torch.arange(len(a)), (a > 0).long()]
        return u.signs(
            self.noise, y.rate(self.r, a, z, b * self.hidden, self.wire, COEFF)
        )


def wants(p):
    return (15 / 16 - torch.maximum(p, 1 - p)) * 20 > 2


def update(rule, post, r, obs):
    a, z, b, d = obs
    code = o.token(a, z) - 12
    v = r[torch.arange(len(a)), rule.source[code]] * rule.polarity[code]
    good = rule.first * r[:, 2] * a
    gap = (7 + 3 * good) * b * v
    win = 16 + 3 * good
    left, right = (torch.where(d > 0, v, 32 - v) for v in (win + gap, win - gap))
    return 1 / 8 + 3 / 4 * u.condition(post, left, right)


def write(lower, values):
    delta = torch.zeros_like(lower.cache.state)
    q = lower.q[:, 0]
    scale = math.sqrt(q.size(1))
    raw = o.b.raw(lower, lower.cache)[:, 0, 0]
    if (q.square().sum(1) == 0).any():
        raise ArithmeticError("zero action axis")
    delta[:, 0, :, 0] = q * ((values[:, 2] - raw) * scale / q.square().sum(1))[:, None]
    axis = c.current_axis(lower.q)
    block = lower.cache.state[:, 1:3]
    plus = values[:, :2] > 0
    choose = torch.stack((~plus, plus), -1)
    current = (block * choose[:, :, None, :]).sum(-1)
    other = (block * (~choose)[:, :, None, :]).sum(-1)
    proj = (current * axis).sum(-1)
    short = (other.norm(dim=-1) + 1).square() - current.square().sum(-1)
    # Positive root in the direction that increases the column energy.
    size = short.clamp_min(0) / (
        (proj.square() + short.clamp_min(0)).sqrt() + proj.abs()
    ).clamp_min(1e-30)
    step = axis * (size * o.b.classify(proj))[:, :, None]
    delta[:, 1:3] = step[:, :, :, None] * choose[:, :, None, :]
    return delta


def read(state, rule, a, z):
    code = o.token(a, z) - 12
    head = 1 + rule.source[code]
    # The literal path does not retain a difference or a reference copy.
    lo = o.logical(state)[0].state
    energy = lo[torch.arange(len(a)), head].square().sum(1)
    return o.b.classify(energy[:, 1] - energy[:, 0]) * rule.polarity[code]


def consume(stack, state, a, z):
    token = o.token(a, z)
    lo, *upper = state.caches
    x = stack.ctx.net.w["model.embed_tokens.weight"][token]
    lower = o.project(stack.nets[0], lo, x)
    delta = None if state.residual is None else o.transport(lower, state.residual)
    return s.advance(stack, upper, x, lower, delta, delta is not None)


def invoke(stack, rule, setup, r, env, mode):
    lower, upper, x = setup
    delta = write(lower, r)
    if mode == "off":
        delta.zero_()
    early = s.advance(stack, upper, x, lower, delta, mode == "expanded")
    a = o.b.classify(early.logit[:, 0, 0]) * rule.first
    z = env.ask(a)
    if mode != "after":
        b = read(early.next, rule, a, z)
    later = consume(stack, early.next, a, z)
    if mode == "after":
        code = o.token(a, z) - 12
        values = later.logit[torch.arange(len(a)), 1 + rule.source[code]]
        b = o.b.classify(c.decode(values, "choice")) * rule.polarity[code]
    report = o.Observation(a, z, b, env.finish(a, b))
    info = {}
    if mode == "before":
        # C-only audit after both decisions, keeping the actual token.
        isolated = delta.clone()
        isolated[:, 1:3] = 0
        one = s.advance(stack, upper, x, lower, isolated, False)
        two = consume(stack, one.next, a, z)
        info = {
            "read_max": o.error(one.logit, early.logit)["maximum"],
            "first_h4": o.error(one.h4, early.h4)["changed"],
            "next_h4": o.error(two.h4, later.h4)["changed"],
            "next_h4_max": o.error(two.h4, later.h4)["maximum"],
            "delta_max": float(delta.flatten(1).norm(dim=-1).max()),
            "columns": int((delta.norm(dim=2) > 0).sum()),
            "relation_columns": int((delta[:, 1:3].norm(dim=2) > 0).sum()),
        }
    return report, (early, later), info


def compare(paths):
    scores = {}
    ref = paths["before"]
    base = ref[:, :, 4] > 0
    for name, path in paths.items():
        hit = path[:, :, 4] > 0
        probes = int((path[:, :, 0] != 0).sum())
        paid = int((path[:, :, 1] > 0).sum())
        diff = (path != ref).any(2)
        action_diff = (path[:, :, [1, 3]] != ref[:, :, [1, 3]]).any(2)
        scores[name] = {
            "hits": int(hit.sum()),
            "positive": paid,
            "calls": probes,
            "net32": 32 * int(hit.sum()) - 2 * (probes + paid),
            "event_diff": int(diff.sum()),
            "stream_diff": int(diff.any(0).sum()),
            "choices_different": int(action_diff.sum()),
            "streams_with_different_choices": int(action_diff.any(0).sum()),
            "fixed": int((base & ~hit).sum()),
            "lost": int((~base & hit).sum()),
        }
    return scores


def merge(rows):
    return {
        key: (max if key.endswith("_max") else sum)(r[key] for r in rows)
        for key in rows[0]
    }


@torch.no_grad()
def run(plan, wire):
    stack = o.t.make(plan["net"])
    rule = s.estimate(y.history(plan["past"], 4096, wire, COEFF))
    prefixes = 24 + torch.randint(4, (u.T, u.N), generator=y.n.rng(plan["prefix"]))
    priors = {m: u.initial(u.N) for m in MODES}
    paths = {m: [] for m in MODES}
    stats = []
    for raw, prefix in zip(u.events(plan, wire), prefixes, strict=True):
        env = Device(*raw)
        lo, *upper = o.setup(stack, o.Inputs(prefix, None))
        x = stack.ctx.net.w["model.embed_tokens.weight"][o.decision_token(u.N)]
        setup = (o.project(stack.nets[0], lo, x), upper, x)
        records = {}
        for mode in MODES:
            diag = env.diagnose(wants(priors[mode]))
            post = u.diagnostic(priors[mode], diag)
            trust = o.b.classify(post - 0.5)
            r = u.invert_reports(env.r, -trust if mode == "reversed" else trust)
            if mode == "direct":
                obs = s.direct(rule, r, env)
            else:
                obs, records[mode], audit_row = invoke(stack, rule, setup, r, env, mode)
                if mode == "before":
                    stats.append(audit_row)
            paths[mode].append(torch.stack((diag, *obs), 1))
            priors[mode] = update(rule, post, env.r, obs)
        stats[-1]["expansion_max"] = u.error(records["before"], records["expanded"])
    return {
        "seeds": plan,
        "wire": wire,
        "stats": merge(stats),
        "metrics": compare({m: torch.stack(p) for m, p in paths.items()}),
    }


def summary(rows):
    scores = {m: merge([r["metrics"][m] for r in rows]) for m in MODES}
    stats = merge([r["stats"] for r in rows])
    return {
        "events": len(rows) * u.N * u.T,
        "streams": len(rows) * u.N,
        "metrics": scores,
        "stats": stats,
        "matches_external": scores["direct"]["event_diff"] == 0,
        "expanded_ok": scores["expanded"]["event_diff"] == 0
        and stats["expansion_max"] <= 1e-8,
        "preserved_first": stats["read_max"] <= 1e-8 and stats["first_h4"] == 0,
    }


if __name__ == "__main__":
    plans = iter(audit([2108001 + 100 * j for j in range(8)]))
    o.t.setup()
    groups = {}
    for group, wires in y.families().items():
        rows = [run(next(plans), wires[i]) for i in (1, 2, 4, 5)]
        groups[group] = {"rows": rows, "summary": summary(rows)}
    print(
        json.dumps(
            {
                "groups": groups,
                "note": "An extra read of one committed two-column head precedes the update. No sign table or prospective projection. Known hazard, external posterior. Simulated fees in 32nds. Paired comparisons favor before.",
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
