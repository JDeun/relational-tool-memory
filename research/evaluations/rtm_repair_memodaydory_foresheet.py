"""FORESHEET. Bayes plans for a new tool with at most two diagnostic events."""

import json
from functools import cache
from itertools import combinations, product
from typing import NamedTuple

import torch

COST = 1 / 128
KINDS = ("F", "Z", "joint")


class Policy(NamedTuple):
    answers: torch.Tensor
    actions: torch.Tensor


def rates(flip=False):
    """One row per (p,e), in p-major order. A domain shift changes e, not p."""
    pairs = torch.tensor(
        list(product((0.125, 0.5, 0.875), (0.125, 0.375))), dtype=torch.double
    )
    if flip:
        pairs[:, 1] = 1 - pairs[:, 1]
    return pairs


def _best(scores):
    """Choose the first near-maximum in the supplied priority order."""
    return (scores >= scores.amax(-1, keepdim=True) - 1e-12).to(torch.uint8).argmax(-1)


@cache
def _kernel(kind, flip):
    p, e = rates(flip).unbind(-1)
    # F and Z of the final event share the same F. Probes are separate events.
    joint = torch.stack(((1 - p) * (1 - e), (1 - p) * e, p * e, p * (1 - e)), 1)
    z = joint[:, 1] + joint[:, 3]
    if kind == "joint":
        response = joint
    elif kind in ("F", "Z"):
        a = p if kind == "F" else z
        response = torch.stack((1 - a, a), 1)
    else:
        raise ValueError(kind)
    # Every possible observation has its own branch, not a mixture of channels.
    step = torch.stack((1 - z, z, 1 - e, e), 1)
    two = (step[:, :, None] * step[:, None, :]).flatten(1)
    reach = torch.cat((torch.ones_like(p[:, None]), step, two), 1)
    return (reach[:, :, None] * response[:, None, :]).flatten(1)


def _forecast(weights, kind, flip=False):
    if weights.ndim != 2 or weights.shape[1] != 6 or weights.device.type != "cpu":
        raise ValueError("Expected a batch of six CPU weights per row")
    n = 4 if kind == "joint" else 2
    return (weights.double() @ _kernel(kind, flip)).reshape(len(weights), 21, n)


def _select(values, choice):
    return values.gather(-1, choice.unsqueeze(-1)).squeeze(-1)


def plan(weights, kind):
    """Use common tool priors. Rows are independent. Branches use BFS indexing."""
    y = _forecast(weights, kind)
    mass = y.sum(-1)
    if kind == "joint":
        # H=(mass + J - probability of the bitwise opposite)/2 for two bits.
        reward = (mass[:, :, None] + 3 * y - y.flip(-1)) / 4
    else:
        reward = y
    answers = _best(reward / mass[:, :, None])
    stop = _select(reward, answers)
    base = len(weights)
    actions = torch.empty((base, 5), dtype=torch.long)
    value = stop[:, 5:]
    for lo, hi in ((1, 5), (0, 1)):
        total = mass[:, lo:hi, None]
        children = value.reshape(base, hi - lo, 2, 2).sum(-1)
        choices = torch.cat((stop[:, lo:hi, None], children - COST * total), -1)
        # Compare conditional utilities. Propagate joint masses, not conditionals.
        selected = _best(choices / total)
        actions[:, lo:hi] = selected
        value = _select(choices, selected)
    return Policy(answers, actions)


def expect(policy, truth, kind, flip=False):
    """Evaluate fixed decisions, including those from another assumed environment."""
    y = _forecast(truth, kind, flip)
    mass = y.sum(-1)
    both = _select(y, policy.answers)
    hits = (
        (mass + both - _select(y, policy.answers ^ 3)) / 2 if kind == "joint" else both
    )
    stop = torch.stack((hits, both, torch.zeros_like(both)), -1)
    base = len(truth)
    value = stop[:, 5:]
    for lo, hi in ((1, 5), (0, 1)):
        children = value.reshape(base, hi - lo, 2, 2, 3).sum(-2)
        children[:, :, :, 2] += mass[:, lo:hi, None]
        choices = torch.cat((stop[:, lo:hi, None, :], children), 2)
        idx = policy.actions[:, lo:hi, None, None].expand(-1, -1, 1, 3)
        value = choices.gather(2, idx).squeeze(2)
    h, j, checks = value[:, 0].unbind(-1)
    return torch.stack((h, j, checks, (h + j) / 2 - COST * checks), 1)


def apply(policy, index, probes):
    """Read only the selected channel on each actually requested fresh event."""
    node = torch.zeros_like(index)
    first = policy.actions[index, 0]
    second = torch.zeros_like(index)
    for depth, choice in enumerate((first, second)):
        active = choice.nonzero().flatten()
        if active.numel() == 0:
            break
        channel = choice[active] - 1
        bit = probes[active, depth, channel]
        node[active] = 4 * node[active] + 1 + 2 * channel + bit
        if depth == 0:
            second[active] = policy.actions[index[active], node[active]]
    return torch.stack((policy.answers[index, node], first, second), 1)


# Independent integer check. Each event is represented by its 64 equally
# likely draws, integrating truth and sensor error before computing utility.
def _events(kind, flip):
    cells = []
    width = 2 if kind == "joint" else 1
    for p, e in product((1, 4, 7), (1, 3)):
        signals = [0, 0]
        pay = [[0, 0, 0] for _ in range(1 << width)]
        for u, v in product(range(8), repeat=2):
            f = int(u < p)
            error = int(v < (8 - e if flip else e))
            z = f ^ error
            signals[0] += z
            signals[1] += error
            target = {"F": f, "Z": z, "joint": 2 * f + z}[kind]
            for answer, row in enumerate(pay):
                row[0] += (4 // width) * (width - (answer ^ target).bit_count())
                row[1] += 4 * (answer == target)
        cells.append((signals, pay))
    return cells


def _integer(prior, cells, fixed=None):
    answers = [0] * 21
    actions = [0] * 5

    def net(row):
        return (row[0] + row[1]) // 2 - row[2] // 128

    def solve(weights, idx, depth):
        stop = []
        for answer in range(len(cells[0][1])):
            score = [
                sum(
                    w * cell[1][answer][j]
                    for w, cell in zip(weights, cells, strict=True)
                )
                * 64**depth
                for j in range(3)
            ]
            stop.append(score)
        a = (
            max(range(len(stop)), key=lambda i: net(stop[i]))
            if fixed is None
            else fixed[0][idx]
        )
        answers[idx] = a
        if not depth:
            return stop[a]
        options = [stop[a]]
        for channel in range(2):
            yes = [w * cell[0][channel] for w, cell in zip(weights, cells, strict=True)]
            no = [64 * w - y for w, y in zip(weights, yes, strict=True)]
            child = 4 * idx + 1 + 2 * channel
            x = solve(no, child, depth - 1)
            y = solve(yes, child + 1, depth - 1)
            combined = [a + b for a, b in zip(x, y, strict=True)]
            combined[2] += 256 * sum(weights) * 64**depth
            options.append(combined)
        k = (
            max(range(3), key=lambda i: net(options[i]))
            if fixed is None
            else fixed[1][idx]
        )
        actions[idx] = k
        return options[k]

    best = solve(prior, 0, 2)
    scale = 256 * sum(prior) * 64**2
    return (answers, actions), [x / scale for x in (*best, net(best))]


def _trace(policy):
    # Give unrequested slots an invalid sentinel to catch any illegal use.
    inputs = []
    references = []
    ids = []
    for i, (answers, actions) in enumerate(
        zip(policy.answers.tolist(), policy.actions.tolist(), strict=True)
    ):
        for a, b in product(range(2), repeat=2):
            trace = [[-100, -100], [-100, -100]]
            k = actions[0]
            t = node = 0
            if k:
                trace[0][k - 1] = a
                node = 2 * k - 1 + a
                t = actions[node]
                if t:
                    trace[1][t - 1] = b
                    node = 4 * node + 2 * t - 1 + b
            ids.append(i)
            inputs.append(trace)
            references.append([answers[node], k, t])
    if apply(policy, torch.tensor(ids), torch.tensor(inputs)).tolist() != references:
        raise ArithmeticError("Branch trace")
    return len(references)


def verify(weights, kind):
    priors = torch.tensor(weights, dtype=torch.double)
    priors /= priors.sum(-1, keepdim=True)
    policy = plan(priors, kind)
    base = _events(kind, False)
    shifted = _events(kind, True)
    regular = []
    flipped = []
    for i, row in enumerate(weights):
        fixed, expected = _integer(row, base)
        if fixed != (policy.answers[i].tolist(), policy.actions[i].tolist()):
            raise ArithmeticError("Conditional policy")
        regular.append(expected)
        flipped.append(_integer(row, shifted, fixed)[1])
    errors = []
    for flip, exact in [(False, regular), (True, flipped)]:
        actual = expect(policy, priors, kind, flip)
        error = (actual - torch.tensor(exact, dtype=torch.double)).abs().max().item()
        if not error <= 1e-12:
            raise ArithmeticError("Evaluation error")
        errors.append(error)
    return {
        "kind": kind,
        "traces": _trace(policy),
        "root": policy.actions[:, 0].bincount(minlength=3).tolist(),
        "maxError": errors,
        "mean": [
            torch.tensor(out, dtype=torch.double).mean(0).tolist()
            for out in (regular, flipped)
        ],
    }


def run():
    cases = (
        [(i,) for i in range(6)] + [tuple(range(6))] + list(combinations(range(6), 2))
    )
    weights = [tuple(int(i in group) for i in range(6)) for group in cases]
    return {
        "experiment": "FORESHEET",
        "priors": len(weights),
        "answersPerPrior": 21,
        "actionsPerPrior": 5,
        "order": ["base", "flip"],
        "metrics": ["hit", "both", "checks", "net"],
        "rows": [verify(weights, k) for k in KINDS],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(run(), sort_keys=True, allow_nan=False))
