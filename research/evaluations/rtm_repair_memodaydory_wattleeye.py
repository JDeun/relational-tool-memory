"""WATTLEEYE. Adapt a latent source-to-meaning convention without test labels."""

import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_gerygone as t
import torch
from rtm_repair_memodaydory_gerygone import a, b, f, g

SEEDS = range(5102101, 5102113)
LENGTHS = (0, 4, 16, 64, 256)


class Choice(NamedTuple):
    action: torch.Tensor
    reply: torch.Tensor
    score: torch.Tensor
    source: torch.Tensor
    probability: torch.Tensor


def evidence(data, frame):
    # The two latent signs are independent. Ignore a common Gaussian factor.
    dots = 1.25 * (data.x @ frame.axes.T)
    return torch.cosh(dots).prod(1), torch.tanh(dots)


def adapt(data, ask, frame, table, method, n):
    # The sign of the command, source and the held-out answer are not provided.
    if n == 0:
        return 0.75
    likelihood, _ = evidence(a.Inputs(data.x[:n], data.history[:n]), frame)
    if method == "blind":
        belief = likelihood.new_zeros(n)
    elif method == "record":
        belief = table[1][a.cell(data.history[:n]), 0, 0]
    else:
        assert method == "sample"
        actions = torch.zeros(len(data.x), dtype=torch.long)
        actions[:n] = 3
        reply = ask(actions)[:n]
        belief = table[1][a.cell(data.history[:n]), 3, reply]
    source = torch.stack([1 - belief, 1 + belief], 1) / 2
    keep = (source * likelihood).sum(1)
    swap = (source * likelihood.flip(1)).sum(1)
    if method == "blind":
        assert torch.equal(keep, swap)
        return 0.75
    return torch.sigmoid(math.log(3.0) + (keep.log() - swap.log()).sum()).item()


def joint(data, table):
    p, m = (x[a.cell(data.history)] for x in table)
    return p[..., None] * torch.stack([1 - m, 1 + m], -1) / 2


def folded(data, frame, table, q):
    """Eliminate the convention first. Last dimension indexes source."""
    weights, z = evidence(data, frame)
    s = joint(data, table)
    likelihood = q * weights + (1 - q) * weights.flip(1)
    val = q * weights * z.diagonal(dim1=1, dim2=2) + (1 - q) * weights.flip(1) * z.flip(
        2
    ).diagonal(dim1=1, dim2=2)
    return s * likelihood[:, None, None, :], s * val[:, None, None, :]


def expanded(data, frame, table, q):
    """Four separate contributions, scored without the folded path."""
    p, m = (v[a.cell(data.history)] for v in table)
    mass = p.new_zeros((*p.shape, 2))
    vote = torch.zeros_like(mass)
    for j in (0, 1):
        z = 1.25 * g.dot(data.x, frame.axes[j])
        likelihood = z[:, 0].cosh() * z[:, 1].cosh()
        for i in (0, 1):
            scale = q if i == j else 1 - q
            w = scale * likelihood[:, None, None] * p * (1 + (2 * i - 1) * m) / 2
            mass[..., i] += w
            vote[..., i] += w * z[:, i].tanh()[:, None, None]
    return mass, vote


def act(mass, vote):
    # Bayes expected reward integrates over unobserved probe replies.
    denom = mass[:, 0].sum((1, 2))[:, None]
    error = ((mass.sum((2, 3)) / denom) - 1).abs().max().item()
    assert error < g.TOL
    utility = (1 + vote.sum(-1).abs().sum(-1) / denom) / 2 - a.COST
    return utility.argmax(1)


def read(mass, vote, action, reply):
    i = torch.arange(len(action))
    post = mass[i, action, reply]
    total = post.sum(-1)
    assert (total > 0).all()
    prob = post / total[:, None]
    score = vote[i, action, reply].sum(-1) / total
    assert score.abs().max() <= 1 + g.TOL
    return Choice(action, reply, score, prob[:, 1] - prob[:, 0], prob)


def choose(data, ask, frame, table, q, implementation=folded):
    mass, vote = implementation(data, frame, table, q)
    action = act(mass, vote)
    return read(mass, vote, action, ask(action))


def check(data, ask, frame, table, q):
    x = choose(data, ask, frame, table, q)
    y = choose(data, ask, frame, table, q, expanded)
    assert torch.equal(x.action, y.action) and torch.equal(x.reply, y.reply)
    assert torch.equal(x.score > 0, y.score > 0)
    error = max((u - v).abs().max().item() for u, v in zip(x[2:], y[2:], strict=True))
    assert error < g.TOL
    return x, error


def train(seed, angle=30):
    axes = t.geometry(seed, angle)
    base = seed + 600000
    table, _ = f.tables(f.observations(base + 20000, axes[0], 0.125), "symmetric")
    inputs, _, truth = t.world(base + 30000, 2048, axes)
    return axes, t.basis(inputs, truth), table, base


def setup(axes, base, flip):
    if flip:
        axes = axes.flip(0)
    offset = base + int(flip) * 100000
    adaptation, ask, _ = t.world(offset + 40000, 256, axes)
    return adaptation, ask, t.world(offset + 50000, 512, axes, True)


def predictions(adapt_data, probe, test, ask, frame, table, flip):
    results = {}
    for name, q in (("old", 1.0), ("equal", 0.5), ("informed", float(not flip))):
        chosen, error = check(test, ask, frame, table, q)
        results[name] = chosen, q, error, 0.0
    for method in ("blind", "record", "sample"):
        for n in LENGTHS:
            q = adapt(adapt_data, probe, frame, table, method, n)
            chosen, error = check(test, ask, frame, table, q)
            results[f"{method}_{n}"] = (
                chosen,
                q,
                error,
                n / 32 if method == "sample" else 0.0,
            )
    return results


def score(pred, truth, flip):
    y = truth.y
    prior = pred["old"][0].score > 0
    out = {}
    for name, (choice, q, error, price) in pred.items():
        guess = choice.score > 0
        ok = guess == y
        paid = float(a.COST[choice.action].sum())
        item = {
            "keep_sum": q,
            "identified": int((q >= 0.5) != flip),
            "max_error": error,
            "answers": len(y),
            "correct": int(ok.sum()),
            "pairs": int(ok.view(-1, 2).all(1).sum()),
            "price": paid,
            "adapt_price": price,
            "net": int(ok.sum()) - paid,
            "all_net": int(ok.sum()) - paid - price,
            "actions": choice.action.bincount(minlength=4).tolist(),
            "fixed": int((ok & (guess != prior)).sum()),
            "lost": int((~ok & (guess != prior)).sum()),
        }
        for other in ("old", "equal"):
            ref = pred[other][0]
            gap = (ok.long() - ((ref.score > 0) == y).long()).view(-1, 2).sum(1)
            item[other] = {"delta": int(gap.sum()), "best_delta": int(gap.max())}
        out[name] = item
    return out


def compare(seeds):
    records = {"keep": [], "swap": []}
    for seed in seeds:
        axes, frame, table, base = train(seed)
        for flip, label in ((False, "keep"), (True, "swap")):
            obs, probe, (test, ask, truth) = setup(axes, base, flip)
            pred = predictions(obs, probe, test, ask, frame, table, flip)
            records[label].append(score(pred, truth, flip))
    summary = {}
    for key, parts in records.items():
        block = b.combine(parts)
        for name, item in block.items():
            item["keep_mean"] = item["keep_sum"] / len(seeds)
            item["by_world"] = [
                [v[name][k] for k in ("keep_sum", "correct", "price")] for v in parts
            ]
            for other in ("old", "equal"):
                stats = item[other]
                stats["min_leave_one_out"] = stats["delta"] - stats["best_delta"]
        summary[key] = block
    mixed = {
        name: {
            k: (3 * summary["keep"][name][k] + summary["swap"][name][k]) / 4
            for k in ("correct", "pairs", "price", "net", "all_net", "identified")
        }
        for name in summary["keep"]
    }
    criterion = all(
        rows["record_256"]["net"] > rows[ref]["net"]
        for rows in (mixed, summary["swap"])
        for ref in ("old", "equal")
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "mixture": mixed,
        "record_pass": criterion,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(compare(SEEDS), sort_keys=True, separators=(",", ":")))
