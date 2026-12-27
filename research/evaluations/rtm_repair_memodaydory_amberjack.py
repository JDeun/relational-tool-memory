"""AMBERJACK. Choose what to verify before a delayed second question."""

import itertools
import json
from typing import NamedTuple

import torch

ACTIONS = ("stop", "link0", "link1", "link2", "repeat", "do0", "do1", "do2")
COST = torch.tensor([0, 1, 1, 1, 4, 8, 8, 8])
CUBE = torch.tensor(list(itertools.product((1, -1), repeat=3)))
BASIC = (14, 4, 12, 14)
SHIFT = (13, 7, 8, 11)
UNIT = 4096
ARMS = ("active", *ACTIONS, "individual", "perfect")
SIGN = torch.tensor([1, -1])


def wiring(base, n=32):
    rows = [
        dict(
            zip(
                ("cal", "wire", "past", "query", "device"), range(b, b + 5), strict=True
            )
        )
        for b in range(base, base + 10 * n, 10)
    ]
    ids = [s for row in rows for s in row.values()]
    if len(ids) != len(set(ids)) or not all(base <= s < base + 1000 for s in ids):
        raise ValueError("seed schedule")
    return rows


def gen(seed):
    return torch.Generator().manual_seed(seed)


def draw(rng, *shape, k=16):
    return torch.randint(k, shape, generator=rng)


def signs(rng, *shape):
    return 1 - 2 * draw(rng, *shape, k=2)


def calibrate(seed, rates):
    control = draw(gen(seed), 128, 4) < torch.tensor(rates)
    return tuple(map(int, torch.round(control.double().sum(0) / 8).clamp(1, 15)))


def types(x):
    return torch.cat((x, -x), -1)


def select(z, k):
    return z[torch.arange(len(z)), k]


def choose(truth, role):
    return truth.gather(
        -1, role.reshape(-1, *([1] * (truth.ndim - 1))).expand(*truth.shape[:-1], 1)
    ).squeeze(-1)


class Ledger(NamedTuple):
    x: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor


class Reply(NamedTuple):
    action: torch.Tensor
    first: torch.Tensor
    code: torch.Tensor


class Device:
    def __init__(self, rates, seeds, n):
        self.r, self.p, self.q, self.m = rates
        self.role = draw(gen(seeds["wire"]), n, k=6)
        log = gen(seeds["past"])
        x = signs(log, n, 3, 2, 3)
        self.swaps = draw(log, n, 3) < self.p
        target = choose(types(x), self.role)
        reported = torch.where(self.swaps[..., None], target.flip(2), target)
        self.repeat = reported[:, 2, 0]
        act = signs(log, n, 3, 2)
        reward = act * reported * torch.where(draw(log, n, 3, 2) < self.r, 1, -1)
        self.ledger = Ledger(*(t.to(torch.int8) for t in (x, act, reward)))
        prompt = gen(seeds["query"])
        self.first = signs(prompt, n, 3)
        self._later = signs(prompt, n, 3)
        self.noise = draw(gen(seeds["device"]), n, 3)
        self.used = False

    def respond(self, action, first):
        if (
            self.used
            or not (first.abs() == 1).all()
            or not ((0 <= action) & (action < 8)).all()
        ):
            raise ValueError("one valid choice per episode")
        self.used = True
        noise = self.noise
        execute = noise[:, 0] < self.q
        careful = noise[:, 1] < self.m
        correct = noise[:, 2] < self.r
        # Relative to the first answer, a failed intervention leaves all signs +.
        affected = execute & (action - 5 == self.role % 3)
        response = (
            first * torch.where(self.role < 3, 1, -1) * torch.where(affected, -1, 1)
        )

        flip = select(self.swaps, (action - 1).clamp(0, 2))
        code = ((response > 0) != correct).long() + 2 * (execute == careful).long()
        code = torch.where(action == 4, ((self.repeat > 0) != correct).long(), code)
        code = torch.where(action <= 3, (flip == careful).long(), code)
        return Reply(action, first, torch.where(action == 0, 0, code))

    def later(self):
        if not self.used:
            raise ValueError("second query is still sealed")
        return self._later

    def answers(self):
        return torch.stack(
            [choose(types(x), self.role) for x in (self.first, self.later())], 1
        )


class Stats(NamedTuple):
    pair: torch.Tensor
    prod: torch.Tensor
    link: torch.Tensor
    terms: torch.Tensor
    base: torch.Tensor
    by_link: torch.Tensor


def chance(cond, rate):
    return torch.where(cond, rate, 16 - rate).long()


def evidence(log, rates):
    r, p, _, m = rates
    x = types(log.x.long())
    receipt = (log.action * log.reward).long()
    predicted = torch.stack([x, x.flip(2)], 2)
    pair = (
        chance(predicted == receipt[:, :, None, :, None], r).prod(3)
        * torch.tensor([16 - p, p])[None, None, :, None]
    )
    prod = pair.sum(2)
    base = prod.prod(1)
    other = torch.stack(
        (prod[:, 1] * prod[:, 2], prod[:, 0] * prod[:, 2], prod[:, 0] * prod[:, 1]), 1
    )
    by_link = pair * other[:, :, None, :]
    link = by_link[:, :, 0] * (16 - m) + by_link[:, :, 1] * m
    repeat = (chance(predicted[:, 2, :, 0] == -1, r) * by_link[:, 2]).sum(1)
    terms = torch.cat((link, repeat[:, None]), 1)
    return Stats(pair, prod, link, terms, base, by_link)


def probe(rates):
    r, _, q, m = rates
    # commanded coordinate, first sign, reply (2 * positive meter + negative Y), role
    y = torch.arange(4)[None, None, :, None]
    sensor = torch.arange(3)[:, None, None, None]
    role = torch.arange(6)[None, None, None, :]
    fixture = SIGN[None, :, None, None] * torch.where(role < 3, 1, -1)
    table = 0
    for ok, prob in ((True, q), (False, 16 - q)):
        target = fixture * torch.where((role % 3 == sensor) & ok, -1, 1)
        table = table + prob * chance((y >= 2) == ok, m) * chance(
            (y % 2 == 1) == (target < 0), r
        )
    return table


def expand(stats, rates):
    w = stats.base
    joint = w.new_zeros(len(w), 8, 2, 4, 6)
    joint[:, 0, :, 0] = w[:, None] * UNIT
    joint[:, 1:5, :, 1] = stats.terms[:, :, None] * 256
    joint[:, 1:5, :, 0] = (w[:, None, None] * 16 - stats.terms[:, :, None]) * 256
    joint[:, 5:] = w[:, None, None, None] * probe(rates)
    if not (joint.sum(3) == w[:, None, None] * UNIT).all():
        raise ArithmeticError("lost mass")
    return joint


def enumerated(w):
    # Average of the eight best second answers, scaled by four.
    full = sum(
        torch.maximum(w[..., v > 0].sum(-1), w[..., v < 0].sum(-1)) for v in types(CUBE)
    )
    if (full % 2).any():
        raise ArithmeticError("complementary prompts disagree")
    return full // 2


def reduced(w):
    total = w.sum(-1)
    return 3 * total + (2 * w.amax(-1) - total).clamp_min(0)


def plan(w, x, check=False):
    mask = types(x)[:, None, None, None] == SIGN[None, None, :, None, None]
    eligible = w * mask
    fast = reduced(eligible)
    if check and not torch.equal(fast, enumerated(eligible)):
        raise ArithmeticError("joint contraction")
    mass = w[:, 0, 0].sum((1, 2))[:, None, None]
    cost = mass * COST[None, :, None]
    joint = 64 * fast.sum(-1) - cost
    individual = 64 * enumerated(w).sum(-1) + 256 * eligible.sum((-1, -2)) - cost
    return joint, individual


def best(util, arm):
    if arm in ACTIONS:
        index = ACTIONS.index(arm)
        return torch.full((len(util),), index), SIGN[util[:, index].argmax(1)]
    i = util.flatten(1).argmax(1)
    return i // 2, SIGN[i % 2]


def after(joint, reply):
    return joint[
        torch.arange(len(joint)), reply.action, (reply.first < 0).long(), reply.code
    ]


def answer(w, early, first, later, individual=False):
    if not individual:
        w = w * (types(early) == first[:, None])
    return torch.where((w * types(later)).sum(-1) >= 0, 1, -1)


def verify_link(stats, dev, reply, rates):
    a = reply.action - 1
    audit = (a >= 0) & (a < 3)
    i = a.clamp(0, 2)
    hidden = select(dev.swaps, i)
    pair = select(stats.by_link, i).sum(-1)
    updated = pair * chance(reply.code[:, None] == torch.arange(2), rates[-1])
    old = pair.argmax(1) == hidden
    new = updated.argmax(1) == hidden
    return {
        k: int((audit & c).sum())
        for k, c in (
            ("paid", audit),
            ("swapped", hidden),
            ("before", old),
            ("fixed", new & ~old),
            ("lost", old & ~new),
            ("hit", new),
        )
    }


def metrics(hit, ref, action):
    all_hits = torch.cat((hit, hit.all(1, keepdim=True)), 1)
    baseline = torch.cat((ref, ref.all(1, keepdim=True)), 1)
    counts = all_hits.sum(0)
    cost = COST[action].sum()
    d = {"fee256": int(cost), "net256": int(counts[-1] * 256 - cost)}
    for i, k in enumerate(("first", "second", "pair")):
        ok = all_hits[:, i]
        b = baseline[:, i]
        d[k] = int(counts[i])
        d[k + "_fixed"] = int((b & ~ok).sum())
        d[k + "_lost"] = int((ok & ~b).sum())
    return d


def environment(seeds, rates, n):
    fit = calibrate(seeds["cal"], BASIC)
    template = Device(rates, seeds, n)
    stats = evidence(template.ledger, fit)
    joint = expand(stats, fit)
    prize, total = plan(joint, template.first, True)
    assume = expand(stats, (*fit[:2], 16, fit[3]))
    blind = plan(assume, template.first)[0]
    data = {}
    for arm in ARMS:
        dev = Device(rates, seeds, n)
        score = blind if arm == "perfect" else total if arm == "individual" else prize
        action, first = best(score, arm)
        reply = dev.respond(action, first)
        post = after(assume if arm == "perfect" else joint, reply)
        second = answer(post, dev.first, first, dev.later(), arm == "individual")
        hit = torch.stack((first, second), 1) == dev.answers()
        if arm == "active":
            ref = hit
            links = verify_link(stats, dev, reply, fit)
        data[arm] = metrics(hit, ref, action)
        data[arm].update(
            dict(
                zip(ACTIONS, torch.bincount(action, minlength=8).tolist(), strict=True)
            )
        )
    return {"seeds": seeds, "fit": fit, "arms": data, "link": links}


def summarize(rows, focus="active"):
    out = {}
    for arm in rows[0]["arms"]:
        per = [r["arms"][arm] for r in rows]
        d = {k: sum(r[k] for r in per) for k in per[0]}
        for k in ("net256", "pair"):
            delta = [
                row["arms"][focus][k] - a[k] for row, a in zip(rows, per, strict=True)
            ]
            d[k + "_gap"] = sum(delta)
            d[k + "_loo"] = sum(delta) - max(delta)
            d[k + "_wins"] = sum(z > 0 for z in delta)
            d[k + "_losses"] = sum(z < 0 for z in delta)
        out[arm] = d
    return out


def study(rows, n):
    result = {}
    for j, (group, rates) in enumerate((("same", BASIC), ("shift", SHIFT))):
        env = [environment(s, rates, n) for s in rows[16 * j : 16 * j + 16]]
        data = summarize(env)
        result[group] = {
            "rates": rates,
            "rows": env,
            "summary": data,
            "link": {k: sum(e["link"][k] for e in env) for k in env[0]["link"]},
            "passed": all(
                min(data[a][k] for k in ("pair_gap", "net256_gap", "net256_loo")) > 0
                for a in ACTIONS
            ),
        }
    result["note"] = (
        "Each row shares calibration over 512 tools. Positive gaps, fixes, losses and leave-one-environment-out minima use active as reference. Count net256 in units of 1/256. perfect assumes every command succeeds. Two answers on one tool form one observation."
    )
    return result


if __name__ == "__main__":
    seeds = wiring(2401001)
    torch.set_num_threads(1)
    print(json.dumps(study(seeds, 512), sort_keys=True, allow_nan=False))
