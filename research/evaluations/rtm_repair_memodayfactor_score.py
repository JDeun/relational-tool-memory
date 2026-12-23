"""R8808. Isolate source-symbol and wording losses on the same unseen offers."""

import numpy as np
import rtm_repair_memodayfactor_data as data
from rtm_repair_memodayonestate_score import evaluate


def _cell(archive, keys, index):
    if any(archive[key].shape[:1] != (4,) for key in keys):
        raise ValueError("Expected four matched wording and symbol conditions")
    return {key: archive[key][index] for key in keys}


def summarize(future, choice, raw, lock, truth):
    """Keep the original single-state tests separate from the factorial contrasts."""
    train = lock["trainJoint"]
    if (
        train.shape != (2, 3)
        or train.dtype.kind not in "iu"
        or ((train < 0) | (train > 1024)).any()
    ):
        raise ValueError("Expected training joint counts out of 1024 for each reader")
    rows = []
    for cell in range(4):
        math = [_cell(r, ("mathScores", "arithmetic"), cell) for r in raw]
        decisions = _cell(lock, ("pred", "native", "contrast"), cell)
        rows.append(evaluate(future, choice, math, decisions, truth))
    results = {k: np.stack([row[k] for row in rows]) for k in rows[0]}

    # The first bit switches to locker wording, the second to the new symbols.
    s00, s01, s10, s11 = results["joint"] / 256
    conditional = np.stack((s00 - s01, s10 - s11, s00 - s10, s01 - s11), axis=-1)
    symbol = conditional[..., :2].mean(-1)
    wording = conditional[..., 2:].mean(-1)
    interaction = conditional[..., 0] - conditional[..., 1]
    effects = np.stack((symbol, wording, wording - symbol, interaction), axis=-1)
    groups = results["byGroup"]
    group_diff = (groups[1] - groups[2]) / 64
    hypothesis = (effects[:, 1, 2] >= 0.05) & ((group_diff[:, 1] > 0).sum(1) >= 3)
    train_gap = train / 1024 - s00[:, :3]
    return {
        **results,
        "effects": effects,
        "conditional": conditional,
        "groupDiff": group_diff,
        "hypothesis": hypothesis,
        "trainGap": train_gap,
        "trainFail": train_gap[:, 1] >= 0.20,
    }


def report():
    obs, ep, qwen, gemma, lock = map(data.read, range(8803, 8808))
    results = summarize(obs["future"], ep["choice"], (qwen, gemma), lock, data.labels())
    return {
        "run": 8808,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8803, 8808)],
        "layout": (
            "R8783 metrics by cell 00,01,10,11 (wording, symbols). Effects are joint rate "
            "losses for symbols, wording, wording minus symbols (01 minus 10), and interaction. "
            "Conditional losses compare symbols in each wording then wording in each alphabet. "
            "Group differences use 01 minus 10 per 64 orders. Training gaps compare training "
            "to 00 for learned off, internal and explicit. Both gates use the learned internal reader."
        ),
    }, results


if __name__ == "__main__":
    data.io.save(data.file(8808, "score"), *report())
