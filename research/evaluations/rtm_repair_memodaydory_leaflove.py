"""LEAFLOVE. Matched diagnostic strength and revision-safe early stopping."""

import json

import rtm_repair_memodaydory_antwren as q
import torch
from rtm_repair_memodaydory_antwren import D, a, c, l

SEEDS = range(36101001, 36101009)
LEVELS = {"null": 0.0, "weak": 0.5, "good": 0.875, "perfect": 1.0}


def episode(g, u, rng):
    n = len(g)
    row = torch.arange(n)
    f = c.sign((n, 4), rng)
    obs = f[:, :, None] * u + torch.randn((n, 4, 8), generator=rng, dtype=D)
    index = c.uniform((n, 4, 4), rng).argsort(2)[:, :, :2]
    signs = c.sign((n, 4, 2), rng)
    k = torch.randint(4, (n,), generator=rng)
    tags = (3 * signs[:, :, :, None] * a.EYE[index]).reshape(n, 4, 8)
    query = torch.cat((torch.zeros(n, 4, dtype=D), 3 * a.EYE[k]), 1)
    x = torch.cat((obs, tags, query[:, None]), 1)
    truth = f[row[:, None], index[row, k]] * signs[row, k]
    t = truth[row, (g < 0).long()]
    latent = torch.cat((g[:, None], truth, t[:, None]), 1)

    uniform = c.uniform((n, 4), rng)

    def env(rates):
        def execute(actions, selected=None):
            idx = row if selected is None else row[selected]
            chosen = actions[idx]
            mask = uniform[idx, chosen] < (1 + rates[chosen]) / 2
            return latent[idx, chosen] * torch.where(mask, 1.0, -1.0)

        return execute

    return x, t, env


def check(post, rates, k):
    z, s, cross = q.contract(post)
    idx = torch.arange(len(s))
    return (s.abs() - (rates[k] * cross[idx, k]).abs()) > 1e-12 * z


def conditional(state, rates, k, idx, out):
    w = state.clone()
    w[idx] = q.update(w[idx], rates, k[idx], out)
    z, s, _ = q.contract(w)
    return s / z


def evaluate(true, rates, env, w, dirty, raw, off, inverted, y):
    execute = env(true)
    j, _ = q.plan(w, rates, "planned", False)
    first = execute(j)
    post = q.update(w, rates, j, first)
    bad = q.update(dirty, rates, j, first)
    score, mass = q.score(post, rates, False)
    score.masked_fill_(q.EYE[j].bool(), -torch.inf)
    k = q.choose(score / mass[:, None])
    current = check(post, rates, k)
    both = current & check(bad, rates, k)
    observed = execute(k, ~both)
    now_only = execute(k, ~current)
    short = conditional(post, rates, k, ~both, observed)
    edited = conditional(bad, rates, k, ~both, observed)
    naive = conditional(bad, rates, k, ~current, now_only)
    assert torch.equal(short > 0, conditional(post, rates, k, ~current, now_only) > 0)
    for state, target in ((bad, edited), (post, short), (bad, edited), (post, short)):
        assert torch.equal(conditional(state, rates, k, ~both, observed), target)
    record, _, _, ans = q.run(w, rates, execute)
    assert torch.equal(j, record[0]) and torch.equal(k, record[2])
    new = q.replay(dirty, rates, record)[-1]
    assert torch.equal(ans > 0, short > 0) and torch.equal(new > 0, edited > 0)
    direct = q.run(w, rates, execute, explicit=True)
    assert all(torch.equal(z, b) for z, b in zip(record, direct[0], strict=True))
    assert torch.equal(ans > 0, direct[-1] > 0)
    arms = {
        "planned": ans,
        "direct": direct[-1],
        "raw": q.run(raw, rates, execute)[-1],
        "off": q.run(off, rates, execute)[-1],
        "inverted": q.run(inverted, rates, execute)[-1],
        "greedy": q.run(w, rates, execute, "greedy")[-1],
    }
    pred = (ans > 0).view(-1, 2)
    return {
        "direction_first": int((j == 0).sum()),
        "direction_any": int(((j == 0) | (k == 0)).sum()),
        "current": int(current.sum()),
        "robust": int(both.sum()),
        "unsafe": int(((naive > 0) != (new > 0)).sum()),
        "score_diff": int(((ans - short).abs() > 1e-12).sum()),
        "edited_score_diff": int(((new - edited).abs() > 1e-12).sum()),
        "arms": {
            key: l.counts(pred, (v > 0).view(-1, 2), (y > 0).view(-1, 2))
            for key, v in arms.items()
        },
    }


@torch.inference_mode()
def wiring(seed):
    rng = torch.Generator().manual_seed(seed + 100)
    cfg, weights, _ = a.fixture(seed, rows=1, length=9)
    net = a.Dory(cfg, weights, a.recurrent)
    u = a.vector(rng)
    axes = a.train(net, u, rng)
    rules, _ = c.calibration("base", rng)
    g, _, r, _ = c.generate("base", 1024, rng)
    bad = r.clone()
    bad[:, 0] *= -1
    lam = rules["policy"][c.index(r)].repeat_interleave(2)
    alt = rules["policy"][c.index(bad)].repeat_interleave(2)
    x, y, env = episode(g.repeat_interleave(2), u, rng)
    evidence = a.decode(net.layer(net.layer(x, 0), 1), axes[2])[-1]
    w = q.initial(lam, evidence)
    dirty = q.initial(alt, evidence)
    off = q.initial(lam * 0, evidence)
    inverted = q.initial(-lam, evidence)
    raw = q.initial(lam, a.decode(x, axes[0])[-1])
    coin = c.uniform((512, 4), rng)
    test = {}
    for k, r0 in LEVELS.items():
        true = q.RATES.clone()
        true[0] = r0
        rates = torch.where(coin < (1 + true) / 2, 1.0, -1.0).double().mean(0)
        test[k] = evaluate(true, rates, env, w, dirty, raw, off, inverted, y)
        test[k]["rates"] = rates.tolist()
    return {"seed": seed, "test": test}


def study(seeds=SEEDS):
    wires = [wiring(s) for s in seeds]
    test = {}
    for k in LEVELS:
        rows = [v["test"][k] for v in wires]
        test[k] = {
            j: sum(r[j] for r in rows) for j in rows[0] if j not in ("arms", "rates")
        }
        test[k]["arms"] = l.reduce([v["arms"] for v in rows])
    threshold = test["perfect"]["arms"]["off"]["single"]["delta"]
    passed = all(
        l.wins(test[k]["arms"], "off")
        and test[k]["arms"]["off"]["single"]["delta"] > threshold
        for k in ("null", "weak")
    )
    return {
        "wires": wires,
        "test": test,
        "substitute": passed,
        "restored": True,
        "exact": True,
        "saving": all(v["robust"] >= 0.05 * len(wires) * 4096 for v in test.values()),
        "candidate": all(l.wins(v["arms"], "direct") for v in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
