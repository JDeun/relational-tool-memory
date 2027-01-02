"""R9602. Exact post hoc limits for a common off/hard/double switch on R9593."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayselectgain_data as m
from rtm_prefix_locks import PINS

REG = "95388afea4596474d056b7d74b0f8463902d67e2"
NAMES = ("score", "verify")


def file(n, label):
    if n not in range(9602, 9604) or label != NAMES[n - 9602]:
        raise ValueError("Unexpected tick cap stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytickcap-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9602]), PINS[n])


def count(scores, tick, truth, labels):
    n = len(truth)
    if (
        not n
        or scores.shape != (2, 26, 3, 16, 16)
        or not np.isfinite(scores).all()
        or truth.shape != (n, 2, 32)
        or not np.isin(truth, (-1, 1)).all()
        or tick.shape != (n, 2, 2, 32)
        or not np.issubdtype(tick.dtype, np.integer)
        or not np.isin(tick, (0, 4, 8)).all()
        or labels.shape != (16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError(
            "Expected finite R9593 grids, hard ticks, twins and endpoint labels"
        )

    # Pool both sites carrying each context and both worlds before optimizing.
    freq = np.zeros((2, 16, 3, 2), dtype=np.int64)
    for regime in range(2):
        for site in range(32):
            side = (truth[..., site] < 0).astype(int)
            np.add.at(freq[regime, site % 16], (tick[:, regime, :, site] // 4, side), 1)

    # The difference of two binary hit indicators equals the difference of their
    # predictions times the signed target. Each path pair uses the same strength.
    vote = (scores[:, [1, 12]] > 0).astype(np.int64) - (scores[:, [14, 19]] > 0)
    sign = 2 * labels.astype(np.int64) - 1
    gain = vote.transpose(0, 3, 4, 2, 1)[..., None] * sign[None, :, :, None, None, :]
    net = np.einsum("mcitsd,rctd->mrcits", gain, freq)
    # Common off contributes zero. Maximize after pooling over all unobservable
    # dimensions. Only the event oracle can maximize before pooling outcomes.
    wins = np.maximum(0, net.max(-1)).sum((2, 3, 4))
    blind = np.maximum(0, net.sum(4).max(-1)).sum((2, 3))
    oracle = np.einsum("mcitd,rctd->mr", np.maximum(0, gain.max(-2)), freq)
    if (blind > wins).any() or (wins > oracle).any():
        raise ValueError("Inconsistent selector bounds")
    return {
        "net": net,
        "wins": wins,
        "blindWins": blind,
        "oracleWins": oracle,
        "upper": wins / (2 * n),
        "blind": blind / (2 * n),
        "oracle": oracle / (2 * n),
        "excluded": wins < 8 * (2 * n),
    }


def report():
    hooks = m.read(9595)["hooks"]
    if hooks.shape != (2,) or hooks.dtype != np.bool_ or not hooks.all():
        raise ValueError("Both R9595 physical checks required")
    policy = m.read(9593)
    truth = m.read(9587)["truth"]
    if truth.shape != (512, 2, 32):
        raise ValueError("Expected the 512 R9587 twin histories")
    labels = m.focus.labels(m.read(9586)["index"]).reshape(16, 16, 2)
    return {
        "run": 9602,
        "registration": REG,
        "sources": [PINS[k] for k in (9586, 9587, 9593, 9595)],
        "layout": "Post hoc internal minus direct Z hits per 512 on R9593 stale DP routes. Each model and error regime optimized separately. Shared off/hard/double by context and item, blind to tick or conditioned on tick (upper). Oracle also sees outcome. Raw counts over 1024 worlds. Net axes model, regime, context, item, right/tie/left, hard/double. Excluded when upper < 8.",
    }, count(policy["scores"], policy["ticks"][0, ..., 1, :], truth, labels)


if __name__ == "__main__":
    io.save(file(9602, "score"), *report())
