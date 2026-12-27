"""TROUT. Plan purchases under learned rates with and without extra rate hypotheses."""

import json

import rtm_repair_memodaydory_perch as p
import torch

DT = p.DT
R = 3 / 4
COST = 7 / 32
TRAIN = (1 / 40, 3 / 10)
DISTRIBUTIONS = {"mixed": TRAIN, "middle": (5 / 32,), "fast": (7 / 16,)}
SEEDS = range(1912101, 1912105)


class Environment:
    def __init__(self, seed, n, length, rates):
        g = torch.Generator().manual_seed(seed)
        self.n = n
        self.length = length

        def toss(prob, columns):
            return (
                2 * (torch.rand((n, columns), generator=g, dtype=DT) < prob).to(DT) - 1
            )

        idx = torch.randint(len(rates), (n,), generator=g)
        h = torch.tensor(rates, dtype=DT)[idx]
        self._y = toss(0.5, 1) * toss(1 - h[:, None], length).cumprod(1)
        self._z = self._y * toss((1 + R) / 2, length)
        self._clone = self._y[:, 0] * toss((1 + R) / 2, 1)[:, 0]
        self._sample = toss(3 / 8, length) > 0

    def check(self, i, action):
        return torch.where(action, self._z[:, i], 0.0)

    def calibrate(self):
        mask = self._sample.clone()
        mask[:, 0] = True
        z = torch.where(mask, self._z, 0.0)
        # Only the first of the simultaneous pair enters the temporal fit.
        k = float((z[:, 0] * self._clone).mean().clamp(0.01, 0.98).sqrt())
        return z, k

    def grade(self, records):
        cand = records["robust2"]
        good = p.decision(cand.scores) >= 0
        good = good == (self._y > 0)
        summary = {}
        for name, item in records.items():
            guess = p.decision(item.scores)
            ok = (guess >= 0) == (self._y > 0)
            points = ok.to(DT) - COST * item.paid.to(DT)
            advantage = (good.to(DT) - COST * cand.paid.to(DT) - points).sum(1)
            summary[name] = {
                "hits": int(ok.sum()),
                "paid": int(item.paid.sum()),
                "net": float(points.sum()),
                "defer": int((guess == 0).sum()),
                "brier": float(((item.scores - self._y).square() / 4).mean()),
                "fixed": int((good & ~ok).sum()),
                "lost": int((ok & ~good).sum()),
                "different_actions": int((cand.paid != item.paid).sum()),
                "different_signs": int((p.decision(cand.scores) != guess).sum()),
                "max_gain": float(advantage.max()),
                "won": int((advantage > 0).sum()),
                "lost_streams": int((advantage < 0).sum()),
            }
        return summary


def learn(seed):
    e = Environment(seed, 512, 32, TRAIN)
    z, k = e.calibrate()
    # Fit two rates with fixed kappa from the same-time check.
    param = torch.nn.Parameter(torch.tensor([-2.0, 0.5], dtype=DT))
    opt = torch.optim.Adam([param], lr=0.075)
    for _ in range(112):
        opt.zero_grad(set_to_none=True)
        loss = p.likelihood(z, 0.499 * param.sigmoid(), k)
        loss.backward()
        opt.step()
    h = (0.499 * param.detach().sigmoid()).sort().values
    return h, k, int(z.count_nonzero()) + len(z)


def compact(w, s, a, k, n):
    """Net twice expected hits minus horizon. Compare check and skip."""
    m = s.sum(-1)
    skip = m.abs()
    pay = torch.maximum(skip, torch.full_like(m, k)) - 2 * COST
    if n == 1:
        return pay - skip
    if n != 2:
        raise ValueError("only two-step decision statistics")
    c = (a * w).sum(-1)
    u = (a * s).sum(-1)
    floor = k - 2 * COST
    skip = skip + u.abs().clamp_min(floor)
    for z in (-k, k):
        pay = pay + 0.5 * torch.maximum((u + z * c).abs(), floor * (1 + z * m))
    return pay - skip


def full(pos, neg, h, k, n):
    """Exact belief tree. Unnormalized branch masses, including skip."""
    if n < 1:
        raise ValueError("short horizon")
    if n == 1:
        now = (pos - neg).sum(-1).abs()
        prob = (pos + neg).sum(-1)
        paid = torch.maximum(now, k * prob) - 2 * COST * prob
        return torch.stack((now, paid), -1)
    # Observation multipliers for skip, paid negative, paid positive.
    u = pos.new_tensor([1, (1 - k) / 2, (1 + k) / 2])[:, None] * pos.unsqueeze(-2)
    v = neg.new_tensor([1, (1 + k) / 2, (1 - k) / 2])[:, None] * neg.unsqueeze(-2)
    immediate = (u - v).sum(-1).abs()
    future = full(u * (1 - h) + v * h, v * (1 - h) + u * h, h, k, n - 1).amax(-1)
    group = immediate + future
    cost = 2 * COST * (pos + neg).sum(-1)
    return torch.stack((group[..., 0], group[..., 1:].sum(-1) - cost), -1)


def simulate(env, h, k, depth, mode="tree", forced=None):
    w = h.new_full((env.n, len(h)), 1 / len(h))
    s = torch.zeros_like(w)
    pos, neg = w / 2, w / 2
    a = 1 - 2 * h
    logs = []
    for i in range(env.length):
        n = min(depth, env.length - i)
        inner = mode == "inner"
        if not inner:
            w, s = pos + neg, pos - neg
        if inner:
            gap = compact(w, s, a, k, n)
        else:
            q = full(pos, neg, h, k, n)
            gap = q[:, 1] - q[:, 0]
        take = gap > 1e-12
        if mode == "always":
            take = torch.ones_like(take)
        if mode == "never":
            take = torch.zeros_like(take)
        if forced is not None:
            take = forced[:, i]
        z = env.check(i, take)
        b = k * z[:, None]
        if inner:
            tw, ts = w + b * s, s + b * w
            den = tw.sum(1, keepdim=True)
            score = ts.sum(1) / den[:, 0]
            w, s = tw / den, a * ts / den
        else:
            u, v = pos * (1 + b), neg * (1 - b)
            den = (u + v).sum(1, keepdim=True)
            score = (u - v).sum(1) / den[:, 0]
            pos, neg = ((1 - h) * u + h * v) / den, ((1 - h) * v + h * u) / den
            if mode == "recent":
                pos = torch.where(take[:, None], (1 + a * b) / 2, pos)
                neg = torch.where(take[:, None], (1 - a * b) / 2, neg)
        logs.append((z, take, score, gap))
    z, take, score, gap = (torch.stack(v, 1) for v in zip(*logs, strict=True))
    return p.Run(z, take, score, w if mode == "inner" else pos + neg, gap)


def evaluate(env, h, k, real):
    grid = torch.cat((h, h.new_tensor([1 / 8, 15 / 32])))
    candidate = simulate(env, grid, k, 2, "inner")
    arms = {"robust2": candidate, "direct": simulate(env, grid, k, 2)}
    for d in (1, 2, 4):
        arms[f"learned{d}"] = simulate(env, h, k, d)
        if d != 2:
            arms[f"robust{d}"] = simulate(env, grid, k, d)
    arms["recent"] = simulate(env, h.mean().reshape(1), k, 1, "recent")
    arms["always"] = simulate(env, grid, k, 1, "always")
    arms["never"] = simulate(env, grid, k, 1, "never")
    oracle = h.new_tensor(real)
    arms["oracle2"] = simulate(env, oracle, R, 2)
    arms["learned_paid"] = simulate(env, h, k, 1, forced=candidate.paid)
    arms["oracle_paid"] = simulate(env, oracle, R, 1, forced=candidate.paid)
    match = arms["direct"]
    return {
        "metrics": env.grade(arms),
        "value_error": float((match.prior - candidate.prior).abs().max() / 2),
        "score_error": float((match.scores - candidate.scores).abs().max()),
        "mass": candidate.mass.mean(0).tolist(),
    }


def run(seed):
    h, k, calls = learn(seed)
    err = max(abs(k - R), *[abs(q - y) for q, y in zip(h.tolist(), TRAIN, strict=True)])
    row = {"seed": seed, "rates": h.tolist(), "k": k, "calls": calls, "max_error": err}
    for i, (key, rates) in enumerate(DISTRIBUTIONS.items(), 1):
        row[key] = evaluate(Environment(seed + 100 * i, 192, 40, rates), h, k, rates)
    return row


def summary(rows, key):
    blocks = [row[key] for row in rows]
    metric = {}
    for name in blocks[0]["metrics"]:
        items = [b["metrics"][name] for b in blocks]
        item = {
            k: sum(z[k] for z in items)
            for k in items[0]
            if k not in ("max_gain", "brier")
        }
        item["brier"] = sum(z["brier"] for z in items) / len(items)
        edges = [
            b["metrics"]["robust2"]["net"] - b["metrics"][name]["net"] for b in blocks
        ]
        item["min_leave_training"] = sum(edges) - max(edges)
        item["min_leave_stream"] = sum(edges) - max(z["max_gain"] for z in items)
        metric[name] = item
    return {
        "metrics": metric,
        "error": max(max(b["score_error"], b["value_error"]) for b in blocks),
        "mass": [
            sum(xs) / len(xs) for xs in zip(*(b["mass"] for b in blocks), strict=True)
        ],
    }


if __name__ == "__main__":
    p.d.setup()
    rows = [run(seed) for seed in SEEDS]
    print(
        json.dumps(
            {"rows": rows, "summary": {k: summary(rows, k) for k in DISTRIBUTIONS}},
            allow_nan=False,
            sort_keys=True,
        )
    )
