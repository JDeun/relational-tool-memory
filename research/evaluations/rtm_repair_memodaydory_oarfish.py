"""OARFISH. Revise a source model online using only the actions actually taken."""

import json
import math
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_barracuda as b
import torch

D, f, s = b.D, b.f, b.s
NAMES = ("filter", "recent", "mix", "cumulative", "factor", "force")
RATES = (1 / 16, 15 / 16)
ROLES = (
    "net",
    "u",
    "v",
    "newer",
    "new_obs",
    "older",
    "old_obs",
    "train",
    "valid",
    "stream",
    "early",
    "late",
    "noise",
)


def schedule(base=2605001, n=16):
    return [
        dict(zip(ROLES, range(i, i + len(ROLES)), strict=True))
        for i in range(base, base + n * 50, 50)
    ]


def examples(axes, seed, n):
    g = f.rng(seed)
    src = (2 * torch.randint(2, (n, 2), generator=g) - 1).to(D)
    words = f.rand(g, n, 6, 8)
    words[:, 0] += 1.75 * src[:, 0:1] * axes[0]
    words[:, -1] += 1.75 * src[:, 1:] * axes[1]
    return words, src


def learn(stack, env, n, tr, va):
    axes = [s.direction(env[k]) for k in ("u", "v")]

    def sample(seed, count):
        w, y = examples(axes, seed, count)
        return {"a": w[:, 0], "b": w[:, -1]}, y

    a, y = sample(env["train"], tr)
    c, v = sample(env["valid"], va)

    def ridge(i, key):
        x = a[key]
        w = torch.stack(
            [
                torch.linalg.solve(x.T @ x + reg * torch.eye(8, dtype=D), x.T @ y[:, i])
                for reg in s.PENALTIES
            ]
        )
        scores = (c[key] @ w.T - v[:, i, None]).square().mean(0)
        return w[int(scores.argmin())]

    models = [ridge(0, "a"), ridge(1, "b")]
    words, src = examples(axes, env["stream"], n)
    early = words[:, 0] @ models[0]
    view = s.extract(stack, words)
    q = torch.stack([early, words[:, -1] @ models[1]], 1).clamp(-1, 1)
    return b.Batch(words, src, view), q


def evidence(log, priors, mode):
    emissions = b.LIK[log.cmd, log.bit]
    if mode == "factor":
        likelihood = (emissions @ priors.T).prod(1)
    else:
        likelihood = emissions.prod(1) @ priors.T
    # The hidden wiring is shared by both probes on a tool.
    return float((likelihood[:, 0].log() - likelihood[:, 1].log()).sum())


def sigmoid(t):
    w = math.exp(-abs(t))
    return (1 if t >= 0 else w) / (1 + w)


def transition(t, log, priors, mode):
    if mode in ("mix", "recent"):
        return t
    posterior = t + evidence(log, priors, mode)
    if mode == "cumulative":
        return posterior
    w = 1 / 8 + 0.75 * sigmoid(posterior)
    return math.log(w / (1 - w))


def initial(mode):
    if mode == "mix":
        return 0.0
    if mode == "recent":
        return math.inf
    return math.log(7.0)


def combine(t, priors):
    w = sigmoid(t)
    return priors[0] * w + priors[1] * (1 - w)


def force(x, p, plan, quota=4):
    """Probe the first parity; choose the continuation for each possible reply."""
    k = min(len(x), quota)
    actions = plan.first.clone()
    actions[:k] = 4
    follow = plan.follow.clone()
    for bit in (0, 1):
        prior = p * b.LIK[4, bit]
        prior = prior / prior.sum()
        mass = b.LIK * prior
        projected = (mass @ b.MAP.flatten(1)).reshape(6, 2, 2, 2)
        score = torch.einsum("bi,ayij->bayj", x[:k], projected)
        cost = (torch.arange(6) > 0).to(D)
        follow[:k, bit] = b.select(score.abs().sum((2, 3)) / 2 - b.FEE * cost, cost)
    return b.Plan(actions, follow)


class Trace(NamedTuple):
    odds: tuple
    post: tuple
    records: tuple


def walk(mode, priors, q, ids, noise, size):
    """The policy has access to the current query and earlier observations only."""
    t = initial(mode)
    states = [t]
    posterior = []
    records = []
    for start in range(0, len(q), size):
        sl = slice(start, start + size)
        p = combine(t, priors)
        plan = b.plans(q[sl], p)["adaptive"]
        if mode == "force":
            plan = force(q[sl], p, plan)
        log = b.execute(plan, ids[sl], noise[sl])
        records.append(log)
        posterior.append(b.replay(p, log))
        t = transition(t, log, priors, mode)
        states.append(t)
    return Trace(tuple(states), tuple(posterior), tuple(records))


def resume(priors, records, prefix=None, start=0):
    if prefix is None and start != 0:
        raise ValueError("missing anchor")
    odds = [initial("filter")] if prefix is None else list(prefix.odds[: start + 1])
    post = [] if prefix is None else list(prefix.post[:start])
    for log in records[start:]:
        p = combine(odds[-1], priors)
        post.append(b.replay(p, log))
        odds.append(transition(odds[-1], log, priors, "filter"))
    return Trace(tuple(odds), tuple(post), tuple(records))


def toggle(trace):
    for index, log in enumerate(trace.records):
        used = (log.cmd[:, 0] != 0).nonzero()
        if len(used):
            values = log.bit.clone()
            values[int(used[0, 0]), 0] ^= 1
            revised = list(trace.records)
            revised[index] = b.Records(log.cmd, values)
            return index, tuple(revised)
    return None, None


def snapshot(trace, q, tap):
    odds = torch.tensor(trace.odds, dtype=D)
    post = torch.cat(trace.post)
    m = b.matrix(post)
    score = b.write(tap, q, m)
    return odds, post, m, score, b.decisions(score)


def verify(left, right):
    if not all(f.equal(x, y) for x, y in zip(left, right, strict=True)):
        raise ArithmeticError("replay mismatch")


def edit(priors, q, tap, trace):
    i, logs = toggle(trace)
    if i is None:
        return None
    # Commands and all other observations are immutable, including the second reply.
    actual = snapshot(trace, q, tap)
    corrected = resume(priors, logs, trace, i)
    new = snapshot(corrected, q, tap)
    verify(new, snapshot(resume(priors, logs), q, tap))
    j, original = toggle(corrected)
    undone = resume(priors, original, corrected, j)
    verify(actual, snapshot(undone, q, tap))
    j, again = toggle(undone)
    verify(new, snapshot(resume(priors, again, undone, j), q, tap))
    mask = actual[-1] != new[-1]
    after = sum(len(t.cmd) for t in logs[: i + 1])
    return {
        "block": i,
        "changed": int(mask.sum()),
        "downstream": int(mask[after:].sum()),
        "odds_changed": int((new[0] != actual[0]).sum()),
        "later_observations": int(sum((r.cmd > 0).sum() for r in logs)) - 1,
    }


def trial(env, first, last, size=64, tr=512, va=128, cal=256):
    stack = f.o.t.make(env["net"])
    n = size * 8
    batch, q = learn(stack, env, n, tr, va)
    tap = batch.view.taps["2"]
    priors = torch.stack(
        [
            b.fit(b.calibration(b.draw_tools(env[key], cal, rate), env[rep]))
            for key, rep, rate in [
                ("newer", "new_obs", first),
                ("older", "old_obs", 1 - first),
            ]
        ]
    )
    ids = torch.cat(
        [
            b.draw_tools(env[key], n // 2, rate)
            for key, rate in [("early", first), ("late", last)]
        ]
    )
    noise = (torch.randint(8, (n, 2), generator=f.rng(env["noise"])) == 0).long()
    paths, trust, audit = {}, {}, {}
    for method in NAMES:
        trace = walk(method, priors, q, ids, noise, size)
        post = torch.cat(trace.post)
        m = b.matrix(post)
        calls = (torch.cat([log.cmd for log in trace.records]) > 0).sum(1)
        pred = b.decisions(b.write(tap, q, m))
        paths[method] = (pred, calls)
        trust[method] = [sigmoid(t) for t in trace.odds]
        direct = b.decisions(b.direct(q, m))
        audit[method] = int((direct != pred).sum())
        if method == "filter":
            repair = edit(priors, q, tap, trace)
            paths["direct"] = direct, calls
            paths["erase"] = b.decisions(b.write(tap, q, 0 * m)), calls
            paths["reverse"] = b.decisions(b.write(tap, q, -m)), calls
    s.check(stack, batch.words, batch.view)
    source = torch.arange(2)[None] ^ b.BITS[ids, 0:1]
    truth = batch.src.gather(1, source) * (1 - 2 * b.BITS[ids, 1:])

    def compare(sl):
        panel = {k: (y[sl], u[sl]) for k, (y, u) in paths.items()}
        panel["adaptive"] = panel.pop("filter")
        arms = b.compare(panel, truth[sl])
        arms["filter"] = arms.pop("adaptive")
        return arms

    return {
        "seeds": env,
        "first": first,
        "last": last,
        "trust": trust,
        "direct_differences": audit,
        "repair": repair,
        "early": compare(slice(None, n // 2)),
        "late": compare(slice(n // 2, None)),
        "full": compare(slice(None)),
    }


def summarize(rows):
    def section(tag):
        results = {}
        for method in rows[0][tag]:
            arms = [r[tag][method] for r in rows]
            totals = {k: sum(v[k] for v in arms) for k in arms[0]}
            for field in ("net16", "hits", "pair"):
                diffs = [r[tag]["filter"][field] - r[tag][method][field] for r in rows]
                totals[field + "_gap"] = sum(diffs)
                totals[field + "_loo"] = sum(diffs) - max(diffs)
            results[method] = totals
        return results

    return {
        **{k: section(k) for k in ("early", "late", "full")},
        "trust_mean": {
            k: [
                sum(v) / len(rows)
                for v in zip(*(r["trust"][k] for r in rows), strict=True)
            ]
            for k in NAMES
        },
        "direct_differences": {
            k: sum(r["direct_differences"][k] for r in rows) for k in NAMES
        },
    }


def report():
    rows = [
        trial(env, *list(product(RATES, repeat=2))[i // 4])
        for i, env in enumerate(schedule())
    ]
    return {
        "rows": rows,
        "summary": summarize(rows),
        "groups": {str(i // 4): summarize(rows[i : i + 4]) for i in range(0, 16, 4)},
        "note": "Eight groups of 64 different tools per environment. Truth switches only in environments 4..11 after the fourth block. Trust is the forecast probability of the more recent source regime before each block, plus one forecast after the final block. No future score is observed. Only actual replies are used. One revision per environment with a paid action, anchored just before its first affected block. Net16 = 16 * hits - calls. Gaps, fixes and losses refer to filter minus each arm.",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        print(json.dumps(report(), sort_keys=True, allow_nan=False))
