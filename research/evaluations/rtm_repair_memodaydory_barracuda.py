"""BARRACUDA. Conditional source signs, two on-policy probes and a paired read."""

import json
from collections import Counter
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_sardine as s
import torch

D, f = s.D, s.f
TOL = 1e-12
FEE = 1 / 16
BITS = torch.tensor(list(product(range(2), repeat=3)))
COMMANDS = torch.cat((BITS, BITS[:, 0:1] ^ BITS[:, 1:]), 1)
# axes are action (stop=0), observed bit, wiring hypothesis
LIK = torch.zeros((6, 2, 8), dtype=D)
LIK[0, 0] = 1
LIK[1:, 1] = 0.125 + 0.75 * COMMANDS.T.to(D)
LIK[1:, 0] = 1 - LIK[1:, 1]
MAP = torch.stack(
    [
        torch.eye(2, dtype=D).roll(i, 0) * (1 - 2 * torch.tensor([j, k]))
        for i, j, k in BITS.tolist()
    ]
)
SITES = ("0", "2", "4")
SEEDS = ("net", "u", "v", "old", "reports", "fit", "valid", "test", "new", "noise")
MODES = ("adaptive", "fixed", "adaptive_two", "fixed_two")


def schedule(base=2603001, n=16):
    return [
        dict(zip(SEEDS, range(a, a + len(SEEDS)), strict=True))
        for a in range(base, base + n * 50, 50)
    ]


def draw_tools(seed, n, mix):
    g = f.rng(seed)
    grouped = torch.rand(n, 1, dtype=D, generator=g) < mix
    bits = (torch.rand(n, 3, dtype=D, generator=g) < 0.25).long()
    bits = torch.where(grouped, bits[:, 0:1], bits)
    return bits @ torch.tensor([4, 2, 1])


def calibration(ids, seed):
    reports = (
        BITS[ids] ^ (torch.randint(8, (len(ids), 3), generator=f.rng(seed)) == 0).long()
    )
    return reports


def fit(reports):
    idx = torch.arange(1, 4)
    likelihood = LIK[idx, reports].prod(1)
    prior = torch.full((8,), 1 / 8, dtype=D)
    for _ in range(32):
        r = likelihood * prior
        prior = ((r / r.sum(1, keepdim=True)).sum(0) + 1) / (len(r) + 8)
    return prior


def independent(p):
    rates = p @ BITS.to(D)
    return torch.where(BITS.bool(), rates, 1 - rates).prod(1)


def select(values, cost):
    """Tie break by lowest expected calls, then first command."""
    best = values.amax(-1, keepdim=True)
    eligible = values >= best - TOL
    minimum = torch.where(eligible, cost, torch.inf).amin(-1, keepdim=True)
    return (eligible & (cost <= minimum + TOL)).long().argmax(-1)


class Plan(NamedTuple):
    first: torch.Tensor
    follow: torch.Tensor


def plans(q, p):
    """Dynamic program over possible replies, never realized tool outcomes."""
    n = len(q)
    joint = LIK[:, :, None, None] * LIK[None, None, :, :] * p
    # Marginal answer utility is one plus half the L1 norm of the two means.
    coeff = joint @ MAP.flatten(1)
    mean = (q @ coeff.reshape(-1, 2, 2).permute(1, 0, 2).reshape(2, -1)).reshape(
        n, 6, 2, 6, 2, 2
    )
    mass = joint.sum(-1)
    hit = (mean.abs().sum(-1) * 0.5 + mass).sum(-1)
    charge = mass.sum(-1) * (torch.arange(6) > 0)
    first_cost = (torch.arange(6) > 0).to(D)
    utility = hit - FEE * charge
    out = {}
    for mode in MODES:
        u = utility.clone()
        # Stop cannot be followed by a paid command. Zero-probability branch ties never impact a decision.
        u[:, 0, :, 1:] = -torch.inf
        if mode.endswith("_two"):
            u[:, 1:, :, 0] = -torch.inf
        if mode.startswith("fixed"):
            follow = select(u.sum(2), charge.sum(1))[:, :, None].expand(-1, -1, 2)
        else:
            follow = select(u, charge)
        net = u.gather(-1, follow[..., None]).squeeze(-1).sum(-1) - FEE * first_cost
        cost = (
            charge.expand_as(u).gather(-1, follow[..., None]).squeeze(-1).sum(-1)
            + first_cost
        )
        if mode.endswith("_two"):
            net[:, 0] = -torch.inf
        first = select(net, cost)
        out[mode] = Plan(first, follow[torch.arange(n), first])
    return out


class Records(NamedTuple):
    cmd: torch.Tensor
    bit: torch.Tensor

    def corrected(self):
        r = self.bit.clone()
        r[:, 0] ^= (self.cmd[:, 0] > 0).long()
        return Records(self.cmd, r)


def execute(plan, ids, noise):
    def ask(a, i):
        # A stopped row has no observed bit. Zero is a padding symbol here.
        r = torch.zeros_like(a)
        active = a > 0
        r[active] = COMMANDS[ids[active], a[active] - 1] ^ noise[active, i]
        return r

    a = plan.first
    c = ask(a, 0)
    b = plan.follow.gather(1, c[:, None])[:, 0]
    if ((a == 0) & (b != 0)).any():
        raise ValueError("second after stop")
    d = ask(b, 1)
    return Records(torch.stack([a, b], 1), torch.stack([c, d], 1))


def replay(p, log):
    raw = p.expand(len(log.cmd), -1)
    for cmd, bit in zip(log.cmd.T, log.bit.T, strict=True):
        raw = raw * LIK[cmd, bit]
        raw = raw / raw.sum(1, keepdim=True)
    return raw


def matrix(post):
    return (post @ MAP.flatten(1)).reshape(-1, 2, 2)


def decisions(x):
    if not torch.isfinite(x).all():
        raise ArithmeticError("nonfinite")
    return torch.where(x < -TOL, -1, 1)


def write(tap, q, m):
    net, h, step, j = tap
    if j != 0:
        raise ValueError("expected first head")
    queries = step.q.clone()
    queries[:, 0] = f.o.g.s.unit(torch.cat([q, torch.zeros_like(q[:, :1])], 1))
    cache = step.cache
    if m is not None:
        state = cache.state.clone()
        state[:, 0] = 0
        state[:, 0, :2] = m * torch.sign(step.gate[:, :2])[:, None]
        cache = cache._replace(state=state)
    raw = f.o.b.raw(step._replace(q=queries), cache)
    out = f.o.g.post(net, 4, h, step.gate, raw, Counter())
    key = f.o.g.cache._MIX
    mat = net.w[key + "out_proj.weight"] * net.w[key + "norm.weight"][None]
    vec = torch.linalg.solve(mat.T, torch.eye(8, dtype=D)[:, :2])
    return (out - h) @ vec


def direct(q, m):
    return (q[:, :, None] * m).sum(1)


def explicit(q, post):
    # Sum the signed inputs under each possible wiring, before pooling.
    return (post[:, :, None] * torch.einsum("bi,wij->bwj", q, MAP)).sum(1)


class Batch(NamedTuple):
    words: torch.Tensor
    src: torch.Tensor
    view: s.View


def inputs(axes, seed, n):
    g = f.rng(seed)
    src = (2 * torch.randint(2, (n, 2), generator=g) - 1).to(D)
    words = f.rand(g, n, 5, 8)
    words[:, 0] += 1.5 * src[:, 0:1] * axes[0]
    words[:, -1] += 1.5 * src[:, 1:] * axes[1]
    return words, src


def draw(stack, axes, seed, n):
    words, src = inputs(axes, seed, n)
    return Batch(words, src, s.extract(stack, words))


def learn(stack, axes, env, tr, va, n):
    a = draw(stack, axes, env["fit"], tr)
    b = draw(stack, axes, env["valid"], va)
    model = [
        s.fit((a.view.features, a.src[:, j]), (b.view.features, b.src[:, j]))
        for j in range(2)
    ]
    key = min(SITES, key=lambda k: sum(m[1][k]["mse"] for m in model))

    words, src = inputs(axes, env["test"], n)
    early = (words[:, 0] @ model[0][0]["first"]).clamp(-1, 1)
    # Keep the raw source for the baseline and replay only.
    c = Batch(words, src, s.extract(stack, words))
    late = (words[:, -1] @ model[1][0]["input"]).clamp(-1, 1)
    scores = {"stored": torch.stack([early, late], 1)}
    for k in (key, "output"):
        scores[k] = torch.stack([c.view.features[k] @ m[0][k] for m in model], 1).clamp(
            -1, 1
        )
    return c, key, scores


def revisions(tap, q, p, log):
    def run(events):
        w = replay(p, events)
        m = matrix(w)
        return w, m, write(tap, q, m)

    before = run(log)
    # A second replay uses the product of both emission likelihoods.
    for record in (log, log.corrected()):
        raw = LIK[record.cmd, record.bit].prod(1) * p
        if not torch.allclose(
            raw / raw.sum(1, keepdim=True), replay(p, record), rtol=0, atol=1e-14
        ):
            raise ArithmeticError("inconsistent posterior")
    after = run(log.corrected())
    restored = run(log.corrected().corrected())
    reapplied = run(log.corrected().corrected().corrected())
    for left, right in [(before, restored), (after, reapplied)]:
        if not all(f.equal(u, v) for u, v in zip(left, right, strict=True)):
            raise ArithmeticError("event replay changed state or score")
    changed = (decisions(before[2]) != decisions(after[2])).any(1)
    valid = log.cmd[:, 0] != 0
    if (changed & ~valid).any():
        raise ArithmeticError("spurious repair")
    return {
        "eligible": int(valid.sum()),
        "answer_changed": int(changed.sum()),
        "second_fixed": int((log.cmd[:, 1] != 0).sum()),
        "state_changed": int((before[1] != after[1]).any(2).any(1).sum()),
    }


def compare(paths, truth):
    def hit(x):
        return x == truth

    result = {}
    for name, (y, calls) in paths.items():
        ok = hit(y)
        ref = hit(paths["adaptive"][0])
        row = {
            "first": int(ok[:, 0].sum()),
            "second": int(ok[:, 1].sum()),
            "hits": int(ok.sum()),
            "pair": int(ok.all(1).sum()),
            "cost_units": int(calls.sum()),
            "twice": int((calls == 2).sum()),
            "stop": int((calls == 0).sum()),
            "net16": int(16 * ok.sum() - calls.sum()),
            "different": int((y != paths["adaptive"][0]).sum()),
            "fixed": int((ref & ~ok).sum()),
            "lost": int((ok & ~ref).sum()),
            "pair_fixed": int((ref.all(1) & ~ok.all(1)).sum()),
            "pair_lost": int((ok.all(1) & ~ref.all(1)).sum()),
        }
        result[name] = row
    return result


def study(env, old, new, n=512, tr=512, va=128, cal=256):
    stack = f.o.t.make(env["net"])
    axes = tuple(s.direction(env[k]) for k in ("u", "v"))
    batch, key, features = learn(stack, axes, env, tr, va, n)
    reports = calibration(draw_tools(env["old"], cal, old), env["reports"])
    p = fit(reports)
    ids = draw_tools(env["new"], n, new)
    noise = (torch.randint(8, (n, 2), generator=f.rng(env["noise"])) == 0).long()
    paths = {}
    details = {}
    tap = batch.view.taps["2"]
    q = features["stored"]
    for method, prob, query in (
        ("main", p, q),
        ("independent", independent(p), q),
        ("flat", torch.ones_like(p) / 8, q),
        ("swap", p.roll(4), q),
        ("late", p, features[key]),
        ("output", p, features["output"]),
    ):
        candidates = plans(query, prob)
        for mode in MODES if method == "main" else ("adaptive",):
            label = mode if method == "main" else method
            plan = candidates[mode]
            log = execute(plan, ids, noise)
            calls = (log.cmd != 0).sum(1)
            post = replay(prob, log)
            m = matrix(post)
            loc = batch.view.taps[key] if method == "late" else tap
            native = write(loc, query, m)
            paths[label] = (decisions(native), calls)
            details[label] = {
                "first": torch.bincount(log.cmd[:, 0], minlength=6).tolist(),
                "second": torch.bincount(log.cmd[:, 1], minlength=6).tolist(),
                "conditional": int((plan.follow[:, 0] != plan.follow[:, 1]).sum()),
                "vs_direct": int(
                    (decisions(native) != decisions(direct(query, m))).sum()
                ),
            }
            if label == "adaptive":
                audit = revisions(tap, q, p, log)
                empty = matrix(p[None].expand(n, -1))
                paths["skip"] = (
                    decisions(write(tap, q, empty)),
                    torch.zeros_like(calls),
                )
                erase = write(tap, q, m * 0)
                if float(erase.abs().max()) > TOL:
                    raise ArithmeticError("unexpected zero residual")
                for k, val in [
                    ("direct", direct(q, m)),
                    ("explicit", explicit(q, post)),
                    ("erase", erase),
                    ("inverse", write(tap, q, -m)),
                    ("regular", write(tap, q, None)),
                ]:
                    paths[k] = decisions(val), calls
    s.check(stack, batch.words, batch.view)
    # Evaluate only after sealing all predictions. Never propagate these signs back to a policy.
    source = torch.arange(2)[None] ^ BITS[ids, 0:1]
    truth = batch.src.gather(1, source) * (1 - 2 * BITS[ids, 1:])
    return {
        "seeds": env,
        "old": old,
        "new": new,
        "position": key,
        "prior": p.tolist(),
        "repairs": audit,
        "decisions": details,
        "arms": compare(paths, truth),
    }


def summarize(rows):
    def total(tag):
        return {k: sum(v[tag][k] for v in rows) for k in rows[0][tag]}

    arms = {}
    for key in rows[0]["arms"]:
        values = [r["arms"][key] for r in rows]
        t = {k: sum(v[k] for v in values) for k in values[0]}
        for field in ("net16", "hits", "pair"):
            gap = [r["arms"]["adaptive"][field] - r["arms"][key][field] for r in rows]
            t[field + "_gap"] = sum(gap)
            t[field + "_loo"] = sum(gap) - max(gap)
            t[field + "_wins"] = sum(d > 0 for d in gap)
        arms[key] = t
    forced = {}
    for k in ("hits", "pair", "net16"):
        delta = [r["arms"]["adaptive_two"][k] - r["arms"]["fixed_two"][k] for r in rows]
        forced[k] = {"gain": sum(delta), "loo": sum(delta) - max(delta)}
    return {
        "forced": forced,
        "arms": arms,
        "repairs": total("repairs"),
        "positions": dict(Counter(v["position"] for v in rows)),
        "command_change": {
            k: sum(v["decisions"][k]["conditional"] for v in rows) for k in MODES
        },
        "direct_diffs": {
            k: sum(v["decisions"][k]["vs_direct"] for v in rows)
            for k in rows[0]["decisions"]
        },
    }


def report():
    rows = []
    for i, env in enumerate(schedule()):
        old, new = list(product((0.125, 0.875), repeat=2))[i // 4]
        rows.append(study(env, old, new))
    return {
        "summary": summarize(rows),
        "groups": {str(i // 4): summarize(rows[i : i + 4]) for i in range(0, 16, 4)},
        "rows": rows,
        "note": "Each environment contains 512 tools, two answers per tool. Groups low-low, low-high, high-low, high-high. Command 0 stops, 1..5 are swap, polarity 1, polarity 2, swap xor polarity 1 and swap xor polarity 2. Net16 = 16 * hits - number of calls. Arms use adaptive minus control. Forced compares adaptive_two minus fixed_two. Only the primary policy is edited. Replayed from retained records. No responses are shared across policies.",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        print(json.dumps(report(), sort_keys=True, allow_nan=False))
