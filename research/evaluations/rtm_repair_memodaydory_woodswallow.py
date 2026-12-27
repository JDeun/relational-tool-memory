"""WOODSWALLOW. Independently change what source wins and what it looks like."""

import json

import rtm_repair_memodaydory_wattleeye as w
import torch
from rtm_repair_memodaydory_wattleeye import a, g, t

SEEDS = range(5102501, 5102513)
LAWS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
NAMES = ("stable", "meaning", "choice", "both")
PRIOR = torch.tensor([9, 3, 3, 1], dtype=g.D) / 16


def forced(axes, e, seed, n):
    """Set S=+1 before drawing either command. No test or source label."""
    rng = torch.Generator().manual_seed(seed)
    z = 2 * torch.randint(2, (n, 2), generator=rng) - 1
    return 1.25 * z[..., None] * axes[int(e > 0)] + torch.randn(
        n, 2, 8, dtype=g.D, generator=rng
    )


def evidence(passive, controlled, frame, table):
    u, _ = w.evidence(passive, frame)
    h = table[1][a.cell(passive.history), 0, 0]
    passive_prob = torch.stack([1 - h, 1 + h], 1) / 2
    # Only CE can be identified from the uncontrolled cohort.
    ordinary = torch.stack(
        [(passive_prob * (u if c * e == 1 else u.flip(1))).sum(1) for c, e in LAWS], 1
    )
    v = torch.cosh(1.25 * (controlled @ frame.axes.T)).prod(1)
    forced_prob = torch.stack([v[:, int(e > 0)] for _, e in LAWS], 1)
    for cols, p in [(((0, 3), (1, 2)), ordinary), (((0, 2), (1, 3)), forced_prob)]:
        for i, j in cols:
            assert torch.equal(p[:, i], p[:, j])
    return ordinary.log(), forced_prob.log()


def posterior(logs, prior=PRIOR):
    delta = logs - logs.mean(1, keepdim=True)
    return torch.softmax(prior.log() + delta.sum(0), 0)


def worlds(seed, j, axes):
    c, e = LAWS[j]
    base = seed + 1000000 + j * 100000
    assignment = axes if c * e == 1 else axes.flip(0)
    passive, _, _ = t.world(base + 10000, 256, assignment)
    interventions = forced(axes, e, base + 20000, 256)
    data, ask, truth = t.world(base + 30000, 512, assignment, True)
    if c < 0:
        # Opposite source means the other command wins. Only the scorer sees it.
        truth = truth._replace(y=truth.y ^ truth.conflict, source=-truth.source)
    return passive, interventions, data, ask, truth


def possibilities(frame, table, data, prior):
    likelihood, signals = w.evidence(data, frame)
    p = w.joint(data, table)
    mass = torch.zeros_like(p)
    vote = torch.zeros_like(p)
    for weight, (c, e) in zip(prior, LAWS, strict=True):
        for i in range(2):
            s = c * (2 * i - 1)
            idx = int(s > 0)
            style = int(e * s > 0)
            portion = p[..., i] * (weight * likelihood[:, style])[:, None, None]
            mass[..., idx] += portion
            vote[..., idx] += portion * signals[:, idx, style, None, None]
    return mass, vote


def run(frame, table, data, ask, prior):
    mass, vote = possibilities(frame, table, data, prior)
    action = w.act(mass, vote)
    return w.read(mass, vote, action, ask(action))


def change(frame, table, data, response, prior):
    # Replaying an event cannot make a new diagnostic call.
    mass, vote = possibilities(frame, table, data, prior)
    assert torch.equal(w.act(mass, vote), response.action)
    return w.read(mass, vote, response.action, response.reply)


def policy(frame, table, data, ask, ordinary, forced_prob, j):
    first = ordinary[:128]
    second = forced_prob[128:]
    all_logs = torch.cat([first, second], 0)
    sets = {
        "passive": posterior(ordinary),
        "forced": posterior(forced_prob),
        "half": posterior(all_logs),
        "prefix": posterior(first),
        "two_only": posterior(ordinary, PRIOR.new_tensor([0.75, 0.25, 0, 0])),
        "informed": torch.eye(4, dtype=g.D)[j],
    }
    pred = {k: run(frame, table, data, ask, p) for k, p in sets.items()}
    for name, logs in (
        ("prefix", all_logs[:128]),
        ("half", torch.cat((all_logs[:128], second))),
    ):
        recovered = posterior(logs)
        assert torch.equal(sets[name], recovered)
        assert t.b.restored(
            change(frame, table, data, pred[name], recovered), pred[name]
        )
    return sets, pred


def grade(j, sets, pred, truth):
    rows = {}
    y = truth.y
    for name, item in pred.items():
        ok = (item.score > 0) == y
        price = float(a.COST[item.action].sum())
        result = {
            "identified": int(int(sets[name].argmax()) == j),
            "true_mass": float(sets[name][j]),
            "calls": item.action.bincount(minlength=4).tolist(),
            "correct": int(ok.sum()),
            "pairs": int(ok.view(-1, 2).all(1).sum()),
            "price": price,
            "net": int(ok.sum()) - price,
        }
        for ref in ("passive", "forced", "two_only", "prefix"):
            old = (pred[ref].score > 0) == y
            delta = (ok.long() - old.long()).view(-1, 2).sum(1)
            result[ref] = {
                "fixed": int((ok & ~old).sum()),
                "lost": int((old & ~ok).sum()),
                "best_delta": int(delta.max()),
                "delta": int(delta.sum()),
            }
        rows[name] = result
    return rows


def trial(seed):
    axes, frame, table, _ = w.train(seed)
    out = {}
    for j, k in enumerate(NAMES):
        passive, control, data, ask, truth = worlds(seed, j, axes)
        ordinary, forced_prob = evidence(passive, control, frame, table)
        sets, pred = policy(frame, table, data, ask, ordinary, forced_prob, j)
        out[k] = grade(j, sets, pred, truth)
    return out


def study(seeds=SEEDS):
    trials = [trial(seed) for seed in seeds]
    summary = t.b.combine(trials)
    n = len(seeds)
    mixed = {}
    for name in summary["stable"]:
        for label in NAMES:
            stats = summary[label][name]
            for ref in ("passive", "forced", "two_only", "prefix"):
                item = stats[ref]
                item["min_leave_one_out"] = item["delta"] - item["best_delta"]
            stats["by_wiring"] = [
                [tr[label][name][z] for z in ("identified", "correct", "price")]
                for tr in trials
            ]
        mixed[name] = {
            key: sum(
                float(wt) * summary[label][name][key]
                for wt, label in zip(PRIOR, NAMES, strict=True)
            )
            for key in ("correct", "identified", "true_mass", "price", "net", "pairs")
        }
        mixed[name]["accuracy"] = mixed[name]["correct"] / (1024 * n)
        mixed[name]["id_rate"] = mixed[name]["identified"] / n
    passed = all(
        mixed["half"][k] > mixed[j][k]
        for j in ("passive", "forced")
        for k in ("identified", "net")
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "weighted": mixed,
        "passes": passed,
        "restored": True,
        "ambiguities_verified": True,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
