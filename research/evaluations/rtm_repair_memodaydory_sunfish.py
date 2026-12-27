"""SUNFISH. Believe, recheck or reverse a learned rule under persistent drift.

Every action obtains its own selected receipt. Only the evaluator gets hidden
orientation. Revisions can read indexed paid receipts, never the device.
"""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_cuttlefish as c
import torch

y, s, o = c.y, c.s, c.o
DT = o.DT
COEFF = (17, 2, 8, 3)
ROLES = ("net", "past", "environment", "diagnostic", "prefix")
MODES = ("stale", "filter", "always", "adaptive", "memory", "expanded")
N, T = 128, 8


def audit(masters):
    plan = [{name: m + i for i, name in enumerate(ROLES)} for m in masters]
    seeds = [v for p in plan for v in p.values()]
    if len(seeds) != len(set(seeds)) or not all(2106001 <= v < 2107000 for v in seeds):
        raise ValueError("seed collision or range")
    return plan


def signs(noise, threshold):
    return torch.where(noise < threshold, 1, -1)


class Event(NamedTuple):
    r: torch.Tensor
    wire: tuple
    hidden: torch.Tensor
    probes: torch.Tensor
    replies: torch.Tensor
    noise: torch.Tensor

    def diagnose(self, mask):
        value = torch.zeros_like(self.probes)
        value[mask] = self.probes[mask]
        return value

    def ask(self, a):
        if not (a.abs() == 1).all():
            raise ValueError("missing first choice")
        return self.replies[torch.arange(len(a)), (a > 0).long()]

    def finish(self, a, b):
        if not (b.abs() == 1).all():
            raise ValueError("missing second choice")
        # Use the same selected response in the terminal law, no other channel.
        z = self.replies[torch.arange(len(a)), (a > 0).long()]
        limit = y.rate(self.r, a, z, b * self.hidden, self.wire, COEFF)
        return signs(self.noise, limit)


def events(plan, wire, n=N, t=T):
    g = y.n.rng(plan["environment"])

    def draw(k, *dims):
        return torch.randint(k, (t, n, *dims), generator=g)

    h = signs(draw(8), 7).cumprod(0)
    probe = h * signs(
        torch.randint(16, (t, n), generator=y.n.rng(plan["diagnostic"])), 15
    )
    return [
        Event(r, wire, hidden, d, z, w)
        for r, hidden, d, z, w in zip(
            2 * draw(2, 3) - 1, h, probe, 2 * draw(2, 2) - 1, draw(32), strict=True
        )
    ]


class Receipt(NamedTuple):
    r: torch.Tensor
    diag: torch.Tensor
    obs: o.Observation


def wants(p, mode):
    if mode == "always":
        return torch.ones_like(p, dtype=torch.bool)
    if mode in ("stale", "filter"):
        return torch.zeros_like(p, dtype=torch.bool)
    # Gain if the first channel is right. A tie does not trigger a purchase.
    return (15 / 16 - torch.maximum(p, 1 - p)) * 22 > 2


def condition(p, pos, neg):
    a = p * pos
    return a / (a + (1 - p) * neg)


def odds(diag):
    return torch.where(diag == 0, 1, torch.where(diag > 0, 15, 1))


def diagnostic(p, diag):
    return condition(p, odds(diag), odds(-diag))


def likelihood(rule, row):
    a, z, b, d = row.obs
    route = o.token(a, z) - 12
    src = row.r[torch.arange(len(a)), rule.source[route]]
    u = a * rule.first * row.r[:, 2]
    term = (8 + 3 * u) * b * rule.polarity[route] * src
    p = 17 + 2 * u
    return tuple(
        torch.where(d > 0, value, 32 - value) for value in (p + term, p - term)
    )


def next_p(post, rule, row):
    return 1 / 8 + (3 / 4) * condition(post, *likelihood(rule, row))


def invert_reports(r, orientation):
    out = r.clone()
    out[:, :2] *= orientation[:, None]
    return out


def first_step(stack, rule, r, prefix, expanded):
    lo, *upper = o.setup(stack, o.Inputs(prefix, None))
    x = stack.ctx.net.w["model.embed_tokens.weight"][o.decision_token(len(r))]
    lower = o.project(stack.nets[0], lo, x)
    delta = c.write(lower, r, 32, "choice")
    rec = s.advance(stack, upper, x, lower, delta, expanded)
    return o.b.classify(rec.logit[:, 0, 0] * rule.first), rec


def later_step(stack, rule, state, a, z):
    token = o.token(a, z)
    lo, *upper = state.caches
    x = stack.ctx.net.w["model.embed_tokens.weight"][token]
    lower = o.project(stack.nets[0], lo, x)
    delta = None if state.residual is None else o.transport(lower, state.residual)
    second = s.advance(stack, upper, x, lower, delta, delta is not None)
    route = token - 12
    values = second.logit[torch.arange(len(a)), 1 + rule.source[route]]
    return o.b.classify(rule.polarity[route] * c.decode(values, "choice")), second


def live(stack, rule, env, prefix, p, mode):
    diag = env.diagnose(wants(p, mode))
    post = diagnostic(p, diag)
    direction = o.b.classify(post - 0.5)
    adjusted = invert_reports(env.r, direction)
    states = ()
    if mode in ("memory", "expanded"):
        a, first = first_step(stack, rule, adjusted, prefix, mode == "expanded")
        z = env.ask(a)
        b, second = later_step(stack, rule, first.next, a, z)
        obs = o.Observation(a, z, b, env.finish(a, b))
        states = (first, second)
    else:
        obs = s.direct(rule, adjusted, env)
    receipt = Receipt(env.r, diag, obs)
    return (
        receipt,
        p if mode == "stale" else next_p(post, rule, receipt),
        direction,
        states,
    )


def edit(row):
    return row._replace(obs=row.obs._replace(y=-row.obs.y))


def initial(n):
    return torch.full((n,), 7 / 8, dtype=DT)


def replay(rule, ledger):
    p = initial(len(ledger[0].r))
    for row in ledger:
        p = next_p(diagnostic(p, row.diag), rule, row)
    return p


def matrix(rule, row):
    # Unnormalised two-state observation and transition matrix, positive first.
    left, right = likelihood(rule, row)
    like = torch.stack((left * odds(row.diag), right * odds(-row.diag)), 1).to(DT)
    return like[:, :, None] * torch.tensor([[7, 1], [1, 7]], dtype=DT)


def revised(rule, first, suffix):
    start = torch.tensor([7, 1], dtype=DT).expand(len(first.r), 1, 2)
    pair = (start @ matrix(rule, first) @ suffix).squeeze(1)
    return pair[:, 0] / pair.sum(1)


def subset(state, keep):
    return o.State(
        tuple(
            o.g.cache.Cache(cache.tail[keep], cache.state[keep])
            for cache in state.caches
        ),
        None,
    )


class Snapshot(NamedTuple):
    actions: torch.Tensor
    states: list


def held(stack, rule, paid, prefix, p):
    # No environment handle here. Stop when a newly requested response is absent.
    request = wants(p, "memory")
    diag = torch.where(request, paid.diag, 0)
    available = (~request) | (diag != 0)
    trace = torch.zeros(len(p), 5, dtype=torch.long)
    trace[:, 0] = request.long()
    states = []
    if available.any():
        ix = available.nonzero().flatten()
        direction = o.b.classify(diagnostic(p[ix], diag[ix]) - 0.5)
        trace[ix, 1] = direction
        a, first = first_step(
            stack, rule, invert_reports(paid.r[ix], direction), prefix[ix], False
        )
        states.append(first)
        trace[ix, 2] = a
        ok = paid.obs.a[ix] == a
        if ok.any():
            j = ix[ok]
            b, second = later_step(
                stack, rule, subset(first.next, ok), a[ok], paid.obs.z[j]
            )
            states.append(second)
            trace[j, 3] = b
            done = paid.obs.b[j] == b
            trace[j[done], 4] = paid.obs.y[j[done]]
    return Snapshot(trace, states)


def error(left, right):
    return max(
        (
            v["maximum"]
            for a, b in zip(left, right, strict=True)
            for v in o.difference(a, b).values()
        ),
        default=0.0,
    )


def restoration(stack, rule, ledger, prefix):
    first, *tail = ledger[:4]
    paid = ledger[4]
    suffix = torch.eye(2, dtype=DT).expand(len(first.r), 2, 2)
    for row in tail:
        suffix = suffix @ matrix(rule, row)
    records = []
    worst = 0.0
    for version in (edit(first), first, edit(first), first):
        p = revised(rule, version, suffix)
        cold = replay(rule, [version, *tail])
        actual = held(stack, rule, paid, prefix, p)
        baseline = held(stack, rule, paid, prefix, cold)
        if not torch.equal(actual.actions, baseline.actions):
            raise ArithmeticError("revision differs from replay")
        worst = max(
            worst, float((p - cold).abs().max()), error(actual.states, baseline.states)
        )
        records.append(actual)
    for old, new in zip(records[:2], records[2:], strict=True):
        if not torch.equal(old.actions, new.actions):
            raise ArithmeticError("failed withdrawal")
        worst = max(worst, error(old.states, new.states))
    old, good = (r.actions for r in records[:2])
    if not torch.equal(good[:, 4], paid.obs.y):
        raise ArithmeticError("corrected path failed to recover its receipts")
    both = (old[:, 1] != 0) & (good[:, 1] != 0)
    same = (old[:, 3] != 0) & (good[:, 3] != 0)
    return {
        "maximum": worst,
        "request_changed": int((old[:, 0] != good[:, 0]).sum()),
        "trust_changed": int((both & (old[:, 1] != good[:, 1])).sum()),
        "second_changed": int((same & (old[:, 3] != good[:, 3])).sum()),
        "missing_probe": int((old[:, 1] == 0).sum()),
        "missing_first": int(((old[:, 1] != 0) & (old[:, 3] == 0)).sum()),
        "missing_second": int(((old[:, 3] != 0) & (old[:, 4] == 0)).sum()),
        "wrong_history_answered": int((old[:, 4] != 0).sum()),
        "corrected_answered": int((good[:, 4] != 0).sum()),
    }


def observe(rows):
    return torch.stack([torch.stack((v.diag, *v.obs), -1) for v in rows])


def grade(paths, truth, trust):
    changed = torch.zeros_like(truth, dtype=torch.bool)
    changed[1:] = truth[1:] != truth[:-1]
    ref = paths["memory"]
    scores = {}
    for k, data in paths.items():
        hit = data[:, :, 4] > 0
        baseline = ref[:, :, 4] > 0
        fees = (data[:, :, 0] != 0).long() + (data[:, :, 1] > 0).long()
        net = 32 * hit.long() - 2 * fees
        scores[k] = {
            "hits": int(hit.sum()),
            "after_change": int((hit & changed).sum()),
            "orientation": int((truth == torch.stack(trust[k])).sum()),
            "positive": int((data[:, :, 1] > 0).sum()),
            "calls": int((data[:, :, 0] != 0).sum()),
            "net32": int(net.sum()),
            "fixed": int((baseline & ~hit).sum()),
            "lost": int((~baseline & hit).sum()),
            "event_diff": int((data != ref).any(2).sum()),
            "stream_diff": int((data != ref).any(2).any(0).sum()),
        }
    return scores, int(changed.sum())


@torch.no_grad()
def run(plan, wire):
    stack = o.t.make(plan["net"])
    rule = s.estimate(y.history(plan["past"], 4096, wire, COEFF))
    stream = events(plan, wire)
    prefixes = 24 + torch.randint(4, (T, N), generator=y.n.rng(plan["prefix"]))
    ledger = {k: [] for k in MODES}
    trust = {k: [] for k in MODES}
    priors = {k: initial(N) for k in MODES}
    worst = 0.0
    for event, prefix in zip(stream, prefixes, strict=True):
        states = {}
        for k in MODES:
            receipt, priors[k], orientation, states[k] = live(
                stack, rule, event, prefix, priors[k], k
            )
            ledger[k].append(receipt)
            trust[k].append(orientation)
        worst = max(worst, error(states["memory"], states["expanded"]))
    audit = restoration(stack, rule, ledger["memory"], prefixes[4])
    truth = torch.stack([item.hidden for item in stream])
    metrics, changed = grade({k: observe(v) for k, v in ledger.items()}, truth, trust)
    return {
        "seeds": plan,
        "wire": wire,
        "metrics": metrics,
        "changed": changed,
        "maximum": worst,
        "revision": audit,
    }


def summarize(rows):
    def merge(vals, key=""):
        if isinstance(vals[0], dict):
            return {k: merge([v[k] for v in vals], k) for k in vals[0]}
        return max(vals) if key == "maximum" else sum(vals)

    report = merge(
        [{k: v for k, v in row.items() if k not in ("seeds", "wire")} for row in rows]
    )
    scores = report["metrics"]
    for k, record in scores.items():
        for metric in ("hits", "net32"):
            gaps = [
                v["metrics"]["memory"][metric] - v["metrics"][k][metric] for v in rows
            ]
            record["leave_" + metric] = sum(gaps) - max(gaps)
    return {
        **report,
        "streams": len(rows) * N,
        "events": len(rows) * N * T,
        "adaptive_better": all(
            scores["adaptive"]["net32"] > scores[k]["net32"]
            for k in ("stale", "always", "filter")
        ),
        "strict": all(
            scores[k]["leave_" + metric] > 0
            for k in ("adaptive", "expanded")
            for metric in ("hits", "net32")
        ),
        "restored": report["revision"]["maximum"] <= 1e-8,
        "equivalent": report["maximum"] <= 1e-8
        and scores["expanded"]["event_diff"] == 0,
    }


if __name__ == "__main__":
    plans = iter(audit([2106001 + 100 * j for j in range(8)]))
    o.t.setup()
    data = {}
    for name, wires in y.families().items():
        rows = [run(next(plans), wires[i]) for i in (0, 1, 6, 7)]
        data[name] = {"rows": rows, "summary": summarize(rows)}
    print(
        json.dumps(
            {
                "groups": data,
                "note": "Common exogenous device noise. Paid receipts only. Filter and correction ledger external, recurrent state within an event. net32 uses 1/32 units. Fixed/lost favor memory. Step counts do not measure independent samples.",
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
