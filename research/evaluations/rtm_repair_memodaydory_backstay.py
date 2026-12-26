"""BACKSTAY. Choose a distance penalty by retained training BCE only."""

from typing import NamedTuple

import rtm_repair_memodaydory_staysail as s
import rtm_repair_memodaydory_staysail_gate as g
import torch
from torch.nn import functional as F

SEEDS = range(1493101, 1493109)
PENALTIES = (0.7, 0.35, 0.0)
LEVELS = ("embedding", "l0")


def paths(penalty):
    i, j, _, w = g._paths()
    bias = -penalty * (j - i - 1).double()
    w[i, j] = bias.exp()
    return i, j, bias, w


def retained_bce(x, forced, keep, theta, path):
    """Mean across both signs and retained examples after the last update."""
    fold, row = keep.nonzero(as_tuple=True)
    out = g._read(x[row], theta[fold], path)
    losses = F.softplus(-forced[row] * out.logits).mean(1)
    # Each held-out tool has its own denominator, also for unbalanced tools.
    return torch.stack([losses[fold == k].mean() for k in range(len(keep))])


class Bank(NamedTuple):
    inverse: torch.Tensor
    theta: tuple
    losses: torch.Tensor  # (excluded tools followed by full, penalty)


@torch.enable_grad()
def train(x, forced, tools):
    """Fit the three candidates before any validation inputs exist."""
    if len(x) != len(forced) or len(x) != len(tools):
        raise ValueError("Training inputs only")
    groups, inverse = tools.unique(sorted=True, return_inverse=True)
    if len(groups) < 2:
        raise ValueError("Need at least two tools")
    keep = torch.cat(
        (groups[:, None] != tools, torch.ones_like(tools[None], dtype=torch.bool))
    )
    tokens = x[:, : g.TOKENS].detach().contiguous()
    params, losses = [], []
    for penalty in PENALTIES:
        path = paths(penalty)
        theta = g._train(tokens, forced, keep, path[-1])
        params.append(theta)
        losses.append(retained_bce(tokens, forced, keep, theta, path))
    table = torch.stack(losses, dim=1)
    if not table.isfinite().all():
        raise ArithmeticError("Nonfinite training BCE")
    return Bank(inverse, tuple(params), table)


def describe(losses):
    # torch.argmin breaks exact ties in registration order.
    best = losses.argmin(1)
    return {
        "excludedCounts": torch.bincount(best[:-1], minlength=len(PENALTIES)).tolist(),
        "excludedMeanBCE": losses[:-1].mean(0).tolist(),
        "excludedSelectedMeanBCE": float(losses[:-1].amin(1).mean()),
        "fullBCE": losses[-1].tolist(),
        "fullIndex": int(best[-1]),
        "fullSelectedBCE": float(losses[-1].min()),
    }


def predict(bank, x):
    """Read the fixed reference once and replace only changed folds."""
    tokens = x[:, : g.TOKENS].contiguous()
    extra = len(tokens) - len(bank.inverse)
    full = len(bank.losses) - 1
    use = torch.cat((bank.inverse, bank.inverse.new_full((extra,), full)))
    choice = bank.losses.argmin(1)[use]
    default = g._read(tokens, bank.theta[0][use], paths(PENALTIES[0]))
    selected = g.Selection(*(item.clone() for item in default))
    for k, penalty in enumerate(PENALTIES[1:], 1):
        mask = choice == k
        if mask.any():
            changed = g._read(tokens[mask], bank.theta[k][use[mask]], paths(penalty))
            for dest, src in zip(selected, changed, strict=True):
                dest[mask] = src
    if any(not t.isfinite().all() for t in (*selected, *default)):
        raise ArithmeticError("Nonfinite selector")
    return selected, default


@torch.no_grad()
def paired(seed):
    """Pre-fit both layers, then replay one matched STAYSAIL trial per arm."""
    cfg, w, _ = s.fixture(seed)
    net = s.Dory(cfg, w, s.recurrent)
    t = s.scene(seed, 0)
    inputs = {"embedding": t.x, "l0": net.layer(t.x, 0)}
    banks = {key: train(state, t.forced, t.tools) for key, state in inputs.items()}
    training = {key: describe(bank.losses) for key, bank in banks.items()}
    cache = {}

    def run(reference):
        calls = []

        def selector(x, y, tools):
            key = LEVELS[len(calls)]
            calls.append(key)
            if not (torch.equal(y, t.forced) and torch.equal(tools, t.tools)):
                raise ArithmeticError("Unmatched training labels or tools")
            torch.testing.assert_close(x[: len(y)], inputs[key], rtol=1e-12, atol=1e-12)
            if reference:
                state, fixed = cache[key]
                if not torch.equal(state, x):
                    raise ArithmeticError("Unmatched selector inputs")
                return fixed
            selected, fixed = predict(banks[key], x)
            cache[key] = x, fixed
            return selected

        result = s.trial(seed, selector=selector)
        if tuple(calls) != LEVELS:
            raise ArithmeticError("Both selectors required")
        return result

    return training, run(False), run(True)


def compact(row):
    # Aggregate the sixteen replacements via STAYSAIL, not per-row traces.
    return {
        "measures": row["measures"],
        "location": row["location"],
        "wins": row["wins"],
        "leave": {
            key: [item["minSituation"], item["minTool"]]
            for key, item in row["comparisons"].items()
        },
        "strictPass": row["strictPass"],
        "otherControlsPass": row["otherControlsPass"],
        "restored": row["replay"]["restored"],
    }


def differences(training, selected, default):
    hits = (
        selected["measures"]["internal"]["hits"]
        - default["measures"]["internal"]["hits"]
    )
    changes = {"hits": hits}
    for level, info in training.items():
        lower = info["fullSelectedBCE"] < info["fullBCE"][0]
        joint = (
            selected["location"][level]["long"]["joint"]
            - default["location"][level]["long"]["joint"]
        )
        changes[level] = {
            "lowerFullBCE": lower,
            "longJoint": joint,
            "bothImproved": joint > 0 and hits > 0,
            "lowerAndBoth": lower and joint > 0 and hits > 0,
            "lowerWithoutBoth": lower and not (joint > 0 and hits > 0),
        }
    return changes


def pooled(rows):
    total = s.summarize(rows)
    del total["seeds"]
    total["restored"] = True  # summarize rejects any failed or incomplete replay.
    return total


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    selected, default, details = {}, {}, {}
    counts = {}
    deltas = {}
    for seed in SEEDS:
        key = str(seed)
        info, a, b = paired(seed)
        selected[key], default[key] = a, b
        diff = differences(info, a, b)
        s.add_counts(deltas, diff)
        for level, item in info.items():
            tally = counts.setdefault(level, {"full": [0] * 3, "excluded": [0] * 3})
            tally["full"][item["fullIndex"]] += 1
            for index, n in enumerate(item["excludedCounts"]):
                tally["excluded"][index] += n
        details[key] = {
            "training": info,
            "selected": compact(a),
            "default": compact(b),
            "delta": diff,
        }
    return {
        "penalties": PENALTIES,
        "choiceCounts": counts,
        "delta": deltas,
        "selected": pooled(selected),
        "default": pooled(default),
        "seeds": details,
    }


if __name__ == "__main__":
    print(s.display(report()))
