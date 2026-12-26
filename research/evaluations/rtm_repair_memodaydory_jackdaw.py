"""JACKDAW. Decode past signs after independent distractor sequences."""

import json
from collections import Counter

import rtm_repair_memodaydory_grouse as g
import torch

SEEDS = tuple(range(1853101, 1853109))
LAGS = (3, 6, 12)
FEATURES = ("tail", "state")
TRAINING = ("repeated", "random")
COPIES = 8


def tokens(prefixes, seed):
    """Adjacent rows always see the very same intervening tokens."""
    count = len(prefixes) * COPIES
    rng = torch.Generator().manual_seed(seed)
    suffix = torch.randint(13, (count, max(LAGS)), generator=rng)
    prefix = torch.tensor(prefixes).repeat_interleave(2 * COPIES)
    signal = torch.tensor([13, 14]).repeat(count)
    return torch.cat(
        (prefix[:, None], signal[:, None], suffix.repeat_interleave(2, dim=0)), 1
    )


def stream(stack, ids):
    cache = g.k.t.expand(stack.prev[0], len(ids))
    net = stack.nets[0]
    embed = stack.ctx.net.w["model.embed_tokens.weight"]
    calls = Counter()
    for pos, word in enumerate(ids.T):
        cache, _, _ = g.k.g.project(net, cache, embed[word], calls)
        # Position 0 adds the prefix, position 1 carries the signal.
        if pos - 1 in LAGS:
            yield pos - 1, g.features(cache)


def fit_all(runs):
    rows = {str(lag): {} for lag in LAGS}
    heads = {}
    for mode, observations in runs.items():
        for lag, values in observations:
            if lag not in LAGS:
                continue
            data = {}
            for name in FEATURES:
                x = values[name]
                head = g.fit(x)
                heads[mode, lag, name] = head
                data[name] = {"train": g.measure(x, head)}
            rows[str(lag)][mode] = data
    return heads, rows


@torch.no_grad()
def audit(seed):
    stack = g.k.t.make(seed)
    heads, rows = fit_all(
        {
            "repeated": g.stream(stack, g.TRAIN),
            "random": stream(stack, tokens(g.TRAIN, seed + 200)),
        }
    )
    # Both training regimes are frozen before the independent test stream.
    for lag, values in stream(stack, tokens(g.TEST, seed + 400)):
        for mode in TRAINING:
            for name in FEATURES:
                head = heads[mode, lag, name]
                rows[str(lag)][mode][name]["test"] = g.measure(values[name], head)
    return {"seed": seed, "lags": rows}


def evaluate():
    cases = [audit(seed) for seed in SEEDS]
    summary = {
        str(lag): {
            mode: {
                name: {
                    split: g.combine(
                        [r["lags"][str(lag)][mode][name][split] for r in cases]
                    )
                    for split in ("train", "test")
                }
                for name in FEATURES
            }
            for mode in TRAINING
        }
        for lag in LAGS
    }
    return {
        "train_prefix": g.TRAIN,
        "test_prefix": g.TEST,
        "signal_order": [13, 14],
        "sequences_per_prefix": COPIES,
        "penalty": g.PENALTY,
        "cases": cases,
        "summary": summary,
    }


if __name__ == "__main__":
    g.k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
