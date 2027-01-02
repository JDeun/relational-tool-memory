"""R9584. Post hoc ceiling for a shared switch between no, hard and double writing."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayboost_data as b
from rtm_prefix_locks import PINS

REG = "961e0972d7a0f285d638d3e4e8f9e45bd1e55704"
NAMES = ("score", "verify")


def file(n, label):
    if n not in range(9584, 9586) or label != NAMES[n - 9584]:
        raise ValueError("Unexpected strength cap stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaystrengthcap-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9584]), PINS[n])


def count(regular, boost, tick, truth, labels):
    if not np.isin(tick, (0, 4, 8)).all() or tick.shape != (len(truth), 2, 2, 32):
        raise ValueError("Expected hard choices")
    wins = np.zeros((2, 2), np.int64)
    losses = np.zeros_like(wins)
    for ctx in range(16):
        # Two sites share the context. Enumerate their actual decisions in both worlds.
        for site in (ctx, ctx + 16):
            facts = labels[ctx].T[(truth[..., site] < 0).astype(int)]
            selected = tick[..., site]
            for model in range(2):

                def delta(grid, k, i=model, j=ctx, answers=facts):
                    x = grid[i, 0, :, j][k] > 0
                    y = grid[i, 4, :, j][k] > 0
                    return (x == answers[:, None]).astype(np.int8) - (
                        y == answers[:, None]
                    )

                one = delta(regular, selected)
                two = delta(boost, selected // 4)
                # The unedited state is identical, hence an available zero difference.
                wins[model] += ((one > 0) | (two > 0)).sum((0, 2, 3))
                losses[model] += ((one < 0) | (two < 0)).sum((0, 2, 3))
    return wins, losses


def report():
    p = b.read(9574)
    labels = b.focus.labels(b.read(9570)["index"]).reshape(16, 16, 2)
    wins, losses = count(
        p["pred"], p["boost"], p["ticks"][0, ..., 1, :], b.read(9571)["truth"], labels
    )
    return {
        "run": 9584,
        "registration": REG,
        "sources": [PINS[k] for k in (9570, 9571, 9574, 9576)],
        "layout": "Post hoc on R9575. Any shared event-dependent selector including a label oracle. Choose common off, ordinary hard or double hard. Positive and negative achievable excess hits for learned internal vs learned direct Z. Divide by 1024. No new target.",
    }, {"wins": wins, "losses": losses, "upper": wins / 1024, "excluded": wins < 8192}


if __name__ == "__main__":
    io.save(file(9584, "score"), *report())
