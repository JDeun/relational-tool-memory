"""LUNGFISH. Test which transfer modes deserve a continuous diagnostic."""

import json
from collections import Counter
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_tilefish as t
import torch

f, D, o = t.f, t.D, t.o
MODES = torch.tensor([(x, y, 1) for x, y in product((1, -1, 0), repeat=2)], dtype=D)
ARMS = ("adaptive", "stop", "axis1", "axis2", "keep", "ignore", "independent")
NOISE = 0.25


def plan(base, n=16):
    rows = f.plan(base, n)
    for row in rows:
        row["paired"] = row["net"] + 8
    seeds = [v for r in rows for v in r.values()]
    if len(seeds) != len(set(seeds)) or not all(base <= k < base + 1000 for k in seeds):
        raise ValueError("duplicate")
    return rows


def generate(g, n, coupled):
    old = f.rand(g, n, 3)
    choice = torch.randint(4, (n, 2), generator=g)
    if coupled:
        choice[:, 1] = choice[:, 0]
    polar = torch.tensor([1, 1, -1, 0], dtype=D)[choice]
    polar = torch.cat((polar, torch.ones(n, 1, dtype=D)), 1)
    return old, torch.where(polar == 0, f.rand(g, n, 3), old * polar)


class Belief(NamedTuple):
    p: torch.Tensor
    mu: torch.Tensor
    var: torch.Tensor

    def mean(self):
        return (self.p[..., None] * self.mu).sum(1)


def prior(y, pi):
    mu = 0.8 * y[:, None] * MODES[None]
    var = (1 - 0.8 * MODES.square())[None].expand_as(mu)
    return Belief(pi.expand(len(y), 9), mu, var)


def learn(seed, n, coupled):
    g = f.rng(seed)
    source, dest = generate(g, n, coupled)
    y0 = source + 0.5 * f.rand(g, n, 3)
    y1 = dest + 0.5 * f.rand(g, n, 3)
    pi = torch.full((9,), 1 / 9, dtype=D)
    _, mu, var = prior(y0, pi)
    v = var + NOISE

    logp = -0.5 * (v.log() + (y1[:, None] - mu).square() / v).sum(-1)
    for _ in range(32):
        pi = ((logp + pi.log()).softmax(1).sum(0) + 1) / (n + 9)
    return pi


def policy_prior(pi, arm):
    if arm == "independent":
        table = pi.reshape(3, 3)
        return torch.outer(table.sum(1), table.sum(0)).flatten()
    if arm in ("keep", "ignore"):
        one = torch.zeros_like(pi)
        one[0 if arm == "keep" else 8] = 1
        return one
    return pi


def choose(b, horizon, arm):
    if arm in ARMS[1:4]:
        return torch.full((len(b.p),), ARMS.index(arm) - 1)
    centered = b.mu - b.mean()[:, None]
    cov = (centered.mT @ (b.p[..., None] * centered)) + torch.diag_embed(
        (b.p[..., None] * b.var).sum(1)
    )
    utility = (
        cov.square().sum(1)[:, :2]
        / (cov.diagonal(dim1=1, dim2=2)[:, :2] + NOISE)
        * horizon
        / 3
    )
    price = torch.full_like(utility[:, :1], 1 / 8)
    return torch.cat((price, utility), 1).argmax(1)


class Device:
    def __init__(self, env, n, coupled):
        g = f.rng(env["wire"])
        old, self.new = generate(g, n, coupled)
        history = f.rng(env["history"])
        act = f.sign(f.rand(history, n, 3))
        self.original = act, act * (old + 0.5 * f.rand(history, n, 3))
        self.noise = f.rand(f.rng(env["intervene"]), n)
        self.used = False

    def read(self, arm):
        if self.used or not ((arm >= 0) & (arm <= 2)).all():
            raise ValueError("one action only")
        self.used = True
        y = torch.zeros_like(self.noise)
        use = arm > 0
        y[use] = self.new[use, arm[use] - 1] + 0.5 * self.noise[use]
        return y


def condition(b, arm, y):
    x = (arm[:, None] == torch.arange(1, 4)).to(D)[:, None]
    var = NOISE + f.dot(b.var, x)
    diff = y[:, None] - f.dot(b.mu, x)
    ll = -0.5 * (var.log() + diff.square() / var)
    pi = (b.p.log() + ll).softmax(1)
    pi = torch.where((arm == 0)[:, None], b.p, pi)
    gain = b.var * x / var[..., None]
    # Do not rewrite inactive coordinates, even if the stored value is -0.
    mean = torch.where(x == 0, b.mu, b.mu + gain * diff[..., None])
    return Belief(pi, mean, b.var * (1 - gain))


def predict(b, z):
    prob = torch.erf(
        f.dot(b.mu, z[:, None])
        / (2 * f.dot(b.var, z[:, None].square())).sqrt().clamp_min(1e-20)
    )
    return f.sign(f.dot(b.p, prob))


def same(b, c):
    return all(f.equal(x, y) for x, y in zip(b, c, strict=True))


def purchase(env, n, coupled, pi, horizon, arm):
    device = Device(env, n, coupled)
    action, report = device.original
    old = prior(action * report, policy_prior(pi, arm))
    act = choose(old, horizon, arm)
    y = device.read(act)
    post = condition(old, act, y)
    if arm == "adaptive":
        # Restore by folding the original receipt, never asking another action.
        back = prior(action * report, pi)
        redo = condition(back, act, y)
        if not same(old, back) or not same(redo, post):
            raise ArithmeticError("response replay")
        return old, post, act, device.new, back.mean(), redo.mean()
    return old, post, act


def metric(answers, truth, actions):
    ref = answers["adaptive"] == truth
    out = {}
    for k, answer in answers.items():
        action = actions[k]
        hit = answer == truth
        fee = int((action != 0).sum())
        d = {
            "count": int(hit.sum()),
            "all": int(hit.all(1).sum()),
            "first": int(hit[:, 0].sum()),
            "pair": int(hit[:, :2].all(1).sum()) if hit.size(1) > 1 else 0,
            "fixed": int((ref & ~hit).sum()),
            "lost": int((hit & ~ref).sum()),
            "different": int((ref != hit).sum()),
            "axis1": int((action == 1).sum()),
            "axis2": int((action == 2).sum()),
            "paid": fee,
            "net8": int(hit.sum()) * 8 - fee,
        }
        out[k] = d
    return out


def evaluate(views, policies, truth, old, new, replay, action):
    # Each view uses a fresh question. A replay reuses the actual query stream.
    answers = {k: [] for k in policies}
    answers.update(direct=[], probability=[], withdraw=[])
    actions = {k: v[2] for k, v in policies.items()}
    for k in ("direct", "probability", "withdraw"):
        actions[k] = action
    for tap, z in views:
        for k, item in policies.items():
            y = f.sign(t.write(tap, z, item[1].mean()))
            answers[k].append(y)
        native = answers["adaptive"][-1]
        answers["direct"].append(f.sign(f.dot(z, new.mean())))
        answers["probability"].append(predict(new, z))
        answers["withdraw"].append(f.sign(t.write(tap, z, old.mean())))
        if not f.equal(native, f.sign(t.write(tap, z, replay[1]))) or not f.equal(
            answers["withdraw"][-1], f.sign(t.write(tap, z, replay[0]))
        ):
            raise ArithmeticError("prediction replay")
    return metric(
        {k: torch.stack(v, 1) for k, v in answers.items()},
        torch.stack(truth, 1),
        actions,
    )


def study(env, coupled, n=256, cal=256, tr=512, va=128, steps=t.STEPS):
    stack = o.t.make(env["net"])
    rule = f.rule(env["rule"])
    weights, _, key, _ = t.train(
        t.data(stack, rule, env["train"], tr),
        t.data(stack, rule, env["valid"], va),
        steps,
    )
    pi = learn(env["paired"], cal, coupled)
    results = {}
    for horizon in (1, 4):
        policies = {arm: purchase(env, n, coupled, pi, horizon, arm) for arm in ARMS}

        old, new, act, w, b, r = policies["adaptive"]
        truth = []

        def questions(h=horizon, target=w, labels=truth):
            generator = f.rng(env["question"])
            cache = f.prefix(stack, n)
            last = None
            for _ in range(h):
                x = f.rand(generator, n, 8)
                prev = x * 0 if last is None else last["input"]
                cache, taps, features, last = t.live(stack, cache, x, last)
                z = t.learned(features, weights, key)
                labels.append(f.sign(f.dot(f.response(rule, x, prev), target)))
                yield taps[key + "_0"], z

        metrics = evaluate(questions(), policies, truth, old, new, (b, r), act)
        results[str(horizon)] = {"arms": metrics, "verified": n}
    return {
        "seeds": env,
        "prior": pi.tolist(),
        "position": key,
        "coupled": coupled,
        "results": results,
    }


def summary(rows, horizon):
    arms = [row["results"][str(horizon)]["arms"] for row in rows]
    out = {}
    for key in arms[0]:
        ds = [r[key] for r in arms]
        x = {k: sum(v[k] for v in ds) for k in ds[0]}
        delta = [v["adaptive"]["net8"] - v[key]["net8"] for v in arms]
        x["gap8"] = sum(delta)
        x["loo8"] = sum(delta) - max(delta)
        x["wins"] = sum(v > 0 for v in delta)
        out[key] = x
    return out


def report(rows):
    totals = {
        str(h): {
            k: summary(data, h)
            for k, data in (
                ("coupled", rows[:8]),
                ("independent", rows[8:]),
                ("both", rows),
            )
        }
        for h in (1, 4)
    }

    return {
        "rows": rows,
        "summary": totals,
        "positions": dict(Counter(r["position"] for r in rows)),
        "passed": all(
            min(totals["4"]["both"][k][score] for score in ("gap8", "loo8")) > 0
            for k in ("stop", "axis1", "axis2", "independent")
        ),
        "note": "Gaps and fixes favor adaptive. Cost units are eighths of one correct answer; withdraw keeps the actual cost. H=1 shares the same first query as H=4. Pair is undefined for H=1 and stored as zero. Probability uses the posterior mixture with the learned query rather than the generator. The same 4096 tools are evaluated per horizon. Only each arm's selected reply enters inference.",
    }


if __name__ == "__main__":
    schedule = plan(2508001)
    o.t.setup()
    print(
        json.dumps(
            report([study(e, i < 8) for i, e in enumerate(schedule)]),
            sort_keys=True,
            allow_nan=False,
        )
    )
