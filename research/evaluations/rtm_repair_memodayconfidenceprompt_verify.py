"""R9378. Reconstruct each single-query input, budget and quality gate."""

import numpy as np
import rtm_repair_memodayconfidenceprompt_qwen as m
from rtm_repair_memodayconfidenceprompt_audit import check
from rtm_repair_memodayfocuspair_panel import _labels

eq = np.testing.assert_array_equal


def report():
    db = m.pair.read(9365)
    trust = m.log.read(9363)
    truth = m.log.read(9361)["truth"]
    answers = _labels(db["index"], 936501)
    lookup = m.pair.read(9368)["scores"]
    score = m.read(9377)
    draws = np.random.default_rng(937501)
    edges = np.stack([draws.permutation(4) for _ in range(16)]).flatten()
    picks = draws.integers([128, 6, 3, 2], size=(64, 4))
    seed = np.random.default_rng(937502)
    seq = seed.permutation(64)
    orders = np.array([seed.permutation(8) for _ in range(64)])
    for model in (0, 1):
        raw = m.read(9375 + model)
        eq(raw["sequence"], seq)
        eq(raw["order"], orders)
        eq(raw["keys"][:, 0], edges)
        eq(raw["keys"][:, 1:], picks)
        labels = np.empty(64, int)
        ref = np.empty((64, 8))
        positions = m.pair.read(9366 + model)["positions"]
        for i, (h, w, f, t) in enumerate(picks):
            ctx, num = divmod(i, 4)
            addr = ctx + 16 * t
            edge = edges[i]
            side = int(trust["sign"][h, w, f, addr] < 0)
            level = trust["level"][h, w, f, addr]
            labels[i] = answers[i, edge, int(truth[h, w, addr] < 0)]
            lengths = positions[i, db["index"][i, edge]] + 1
            one = (1, lengths[side], lengths[side])
            two = (2, sum(lengths), 2 * max(lengths))
            eq(
                raw["tokens"][i],
                [two, one if level == 8 else two, one, one, one, two, two, two],
            )
            for arm, j in enumerate([0, 0, 3, 4, 5, 6, 8, 3]):
                ref[i, arm] = lookup[model, j, side, level - 4, ctx, 4 * num + edge]
        result = {k: v[model] for k, v in score.items()}
        check(raw, ref, labels, result)
        eq(result["err"], abs(raw["scores"] - ref).max(0))
        eq(result["flips"], np.count_nonzero((raw["scores"] > 0) != (ref > 0), axis=0))
        stats = result["mean"]
        for i, j in np.ndindex(2, 8):
            fast = result["bounds"][i, j, 0] > 1
            safe = (
                stats[i, 0] >= stats[j, 0]
                and stats[i, 2] <= stats[j, 2]
                and stats[i, 4] <= stats[j, 4]
            )
            eq(result["wins"][i, j], result["valid"] and fast and safe)
        eq(result["save"], result["wins"][1, 0] and stats[1, 7] < stats[0, 7])
    return {
        "run": 9378,
        "registration": m.REG,
        "sources": [
            m.PINS[n] for n in (9361, 9363, 9365, 9366, 9367, 9368, 9375, 9376, 9377)
        ],
        "layout": "Independent addresses, report token counts, timing, correctness and resource gates.",
    }, {"reproduced": np.asarray(True), "save": score["save"], "valid": score["valid"]}


if __name__ == "__main__":
    m.io.save(m.file(9378, "verify"), *report())
