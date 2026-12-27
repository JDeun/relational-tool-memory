"""WOLFFISH. Charge each probe and vary the delay before revising source trust."""

import json
import math
from itertools import product

import rtm_repair_memodaydory_oarfish as m
import torch

b, D, f, s = m.b, m.D, m.f, m.s
RATES = (0.1, 0.9)
PRIMARY = "joint16"
ARMS = {kind + str(n): (kind, n) for n in (4, 16, 64) for kind in ("joint", "factor")}
ARMS.update({k: (k, 16) for k in ("mix", "recent", "cumulative")})


def schedule(base=2606001, n=16):
    return [dict(row, boundary=row["net"] + 15) for row in m.schedule(base, n)]


def observations(axes, seed, n):
    g = f.rng(seed)
    src = (2 * torch.randint(2, (n, 2), generator=g) - 1).to(D)
    words = f.rand(g, n, 4, 8)
    words[:, 0] += 1.6 * src[:, 0:1] * axes[0]
    words[:, -1] += 1.6 * src[:, 1:] * axes[1]
    return words, src


def learn(stack, env, n, tr, va):
    axes = [s.direction(env[k]) for k in ("u", "v")]
    a, y = observations(axes, env["train"], tr)
    c, v = observations(axes, env["valid"], va)

    def ridge(i, k):
        x = a[:, k]
        w = torch.stack(
            [
                torch.linalg.solve(x.T @ x + reg * torch.eye(8, dtype=D), x.T @ y[:, i])
                for reg in s.PENALTIES
            ]
        )
        return w[int((c[:, k] @ w.T - v[:, i, None]).square().mean(0).argmin())]

    wa, wb = ridge(0, 0), ridge(1, -1)
    words, src = observations(axes, env["stream"], n)
    early = words[:, 0] @ wa
    view = s.extract(stack, words)
    q = torch.stack([early, words[:, -1] @ wb], 1).clamp(-1, 1)
    return b.Batch(words, src, view), q


def hazard(size):
    return (1 - 0.75 ** (size / 64)) / 2


def advance(t, log, priors, mode, size):
    if mode in ("mix", "recent", "cumulative"):
        return m.transition(t, log, priors, mode)
    u = m.sigmoid(t + m.evidence(log, priors, mode))
    h = hazard(size)
    next_prob = h + (1 - 2 * h) * u
    return math.log(next_prob / (1 - next_prob))


def predict(q, priors, ids, noise, mode, size):
    if len(q) % size:
        raise ValueError("partial block")
    t = m.initial(mode)
    calls = []
    states = []
    prob = []
    for i in range(0, len(q), size):
        section = slice(i, i + size)
        p = m.combine(t, priors)
        prob.extend([m.sigmoid(t)] * size)
        plan = b.plans(q[section], p)["adaptive"]
        record = b.execute(plan, ids[section], noise[section])
        calls.append((record.cmd > 0).sum(1))
        states.append(b.replay(p, record))
        t = advance(t, record, priors, mode, size)
    return torch.cat(calls), b.matrix(torch.cat(states)), torch.tensor(prob, dtype=D)


def study(env, first, last, tr=512, va=128, cal=256, block=16, arms=None):
    n = block * 32
    if arms is None:
        arms = ARMS
    stack = f.o.t.make(env["net"])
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
    boundary = (
        int(torch.randint(8, 25, (1,), generator=f.rng(env["boundary"])).item()) * block
    )
    ids = torch.cat(
        [
            b.draw_tools(env[key], count, rate)
            for key, rate, count in [
                ("early", first, boundary),
                ("late", last, n - boundary),
            ]
        ]
    )
    noise = (torch.randint(8, (n, 2), generator=f.rng(env["noise"])) == 0).long()
    paths, forecast, audit = {}, {}, {}
    for key, (mode, size) in arms.items():
        calls, mat, trust = predict(q, priors, ids, noise, mode, size)
        native = b.decisions(b.write(tap, q, mat))
        paths[key] = native, calls
        direct = b.decisions(b.direct(q, mat))
        audit[key] = int((native != direct).sum())
        if key == PRIMARY:
            paths["direct"] = direct, calls
        forecast[key] = trust
    s.check(stack, batch.words, batch.view)
    source = torch.arange(2)[None] ^ b.BITS[ids, 0:1]
    truth = batch.src.gather(1, source) * (1 - 2 * b.BITS[ids, 1:])

    def compare(sl):
        panel = {k: (y[sl], u[sl]) for k, (y, u) in paths.items()}
        panel["adaptive"] = panel.pop(PRIMARY)
        scores = b.compare(panel, truth[sl])
        scores[PRIMARY] = scores.pop("adaptive")
        for k, values in scores.items():
            trust = forecast[k if k != "direct" else PRIMARY][sl]
            values["trust"] = float(trust.mean())
            values["favor_old"] = int((trust < 0.5).sum())
        return scores

    return {
        "seeds": env,
        "first": first,
        "last": last,
        "boundary": boundary,
        "diff": audit,
        "full": compare(slice(None)),
        "window": compare(slice(boundary, boundary + 4 * block)),
    }


def summarize(rows):
    def collect(section):
        data = {}
        for k in rows[0][section]:
            total = {
                key: sum(row[section][k][key] for row in rows)
                for key in rows[0][section][k]
            }
            total["trust"] /= len(rows)
            for field in ("hits", "pair", "net16"):
                gap = [r[section][PRIMARY][field] - r[section][k][field] for r in rows]
                total[field + "_gap"] = sum(gap)
                total[field + "_loo"] = sum(gap) - max(gap)
            data[k] = total
        return data

    return {
        "full": collect("full"),
        "window": collect("window"),
        "direct_mismatches": sum(sum(r["diff"].values()) for r in rows),
    }


def report():
    rows = [
        study(env, *list(product(RATES, repeat=2))[i // 4])
        for i, env in enumerate(schedule())
    ]
    return {
        "summary": summarize(rows),
        "groups": {str(i // 4): summarize(rows[i : i + 4]) for i in range(0, 16, 4)},
        "rows": rows,
        "note": "The environment is low-low, low-high, high-low, high-high across the four groups. The boundary is hidden. Window covers 64 tools starting at the boundary. Blocks use only earlier observations to forecast the probability of the more recent regime. Net16 is 16 times total hits less the number of calls. Gains are joint16 minus control. Favor_old counts tools where trust is below 0.5.",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        print(json.dumps(report(), sort_keys=True, allow_nan=False))
