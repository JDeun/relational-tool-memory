"""R9481. Audit bias provenance, native margins, paired shifts and gates."""

import numpy as np
import rtm_repair_memodayanswercenter_qwen as m
import rtm_repair_memodaytwincache_data as h
import rtm_repair_memodaytwinnative_data as n
from rtm_repair_memodaytwinnative_audit import close, decisions, eq, intervals


def report():
    training = n.focus.read(9267)
    held = n.read(9457)
    for field in ("questions", "reports"):
        assert set(held[field].flat).isdisjoint(training["train_" + field].flat)
    ix = training["train_index"]
    eq(np.sort(ix.reshape(64, 8)), np.tile(np.repeat(np.arange(4), 2), (64, 1)))
    old = n.read(9461)
    raw = n.read(9460)["scores"]
    adjusted = m.read(9479)
    result = m.read(9480)
    result["tick"] = old["tick"]
    scores = adjusted["scores"]
    rng = np.random.default_rng(946101)
    freq = np.stack(
        [np.bincount(r, minlength=512) for r in rng.integers(512, size=(4096, 512))]
    ).astype(float)
    take = rng.integers(16, size=(4096, 16))
    for i in range(2):
        train = m.read(9477 + i)
        original = n.read(9458 + i)
        eq(train["tokens"], original["tokens"])
        assert train["nsPeak"].min() > 0
        loc = (
            train["logits"].reshape(16, 2, 2, 2, 4, 2).astype(float).mean((0, 1, 2, 4))
        )
        bias = loc[:, 0] - loc[:, 1]
        close(bias, adjusted["bias"][i])
        offset = np.tile(np.repeat(bias, 4), 2)
        for j in (0, 1, 2, 3, 5, 8, 9):
            close(scores[i, j], raw[i, j] - offset)
        eq(scores[i, 6:8], raw[i, 6:8])
        ends = original["logits"][:, 0, 2].astype(float)
        probs = 1 / (1 + np.exp(ends[..., 1] - ends[..., 0] + offset))
        for level in range(9):
            close(
                scores[i, 4, level],
                (level * probs[:, 0] + (8 - level) * probs[:, 1]) / 4 - 1,
            )
        diff = result["context"][i, 0, 0, 0] - old["context"][i, 0, 0, 0]
        draws = np.take_along_axis(freq @ diff, take, axis=1).sum(1) / 512
        eq(result["interval"][i], np.percentile(draws, [2.5, 97.5]))
        eq(result["delta"][i], diff.sum(1).mean())
    decisions(held["index"], h.read(9453), h.read(9454), scores, result)
    intervals(result)
    valid = n.read(9462)["hooks"]
    eq(
        result["improved"],
        valid & (result["delta"] >= 8) & (result["interval"][:, 0] > 0),
    )
    passes = (result["gain"][:, 0, 0] >= 8) & (result["ci"][:, 0, 0, :, 0] > 0)
    eq(result["effective"], passes[:, 2] & valid)
    eq(
        result["superior"],
        valid
        & passes[:, 1:].all(1)
        & (result["gain"][:, 0, 1][:, [1, 3, 4, 5, 6, 7]] >= -1).all(1),
    )

    def affirmative(x):
        return (x[:, 0].reshape(2, 9, 16, 2, 2, 4) > 0).sum((1, 2, 3, 5))

    return {
        "run": 9481,
        "registration": m.REG,
        "sources": [
            m.PINS[j]
            for j in (
                9267,
                9453,
                9454,
                9457,
                9458,
                9459,
                9460,
                9461,
                9462,
                9477,
                9478,
                9479,
                9480,
            )
        ],
        "layout": "Question-disjoint training split, balanced facts, recomputed margins and paired counts. Affirmative judgments before/after by model and language out of 1152 tick-item pairs.",
    }, {
        "reproduced": np.asarray(True),
        "yes": np.stack([affirmative(raw), affirmative(scores)]),
        **{k: result[k] for k in ("improved", "effective", "superior")},
    }


if __name__ == "__main__":
    m.io.save(m.file(9481, "verify"), *report())
