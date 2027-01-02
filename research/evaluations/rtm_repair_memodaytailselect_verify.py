"""R9517. Rebuild the selector decisions and the matched-rate expectation."""

import numpy as np
import rtm_repair_memodaytailgate_fit as gate
import rtm_repair_memodaytailpair_data as pair
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytailgate_verify import certify, reconstruct
from rtm_repair_memodaytwinnative_audit import close, eq


def aggregate(opened, closed, selected, facts, truth, tick):
    """Sum realized item outcomes, randomizing within language at fixed counts."""
    n = len(truth)
    eq(opened.shape, (4, 9, 16, 16))
    eq(closed.shape, (16, 16))
    eq(selected.shape, (2, 16, 16))
    eq(tick.shape, (n, 2, 32))
    language = (np.arange(16) // 4) % 2
    rate = (
        np.stack(
            [selected[:, :, language == lang].sum((1, 2)) for lang in (0, 1)], axis=1
        )
        / 128
    )
    out = np.zeros((4, 6, n, 16))
    for site in range(32):
        j = site % 16
        side = (truth[:, :, site] < 0).astype(int)
        expected = facts[j].T[side]
        off = (closed[j] == expected).astype(float)
        on = opened[:, :, j][:, tick[:, :, site]] == expected
        # Six allow probabilities per question. The controls open a uniformly
        # chosen subset of 128 items per language without replacement.
        weights = np.vstack(
            (selected[:, j], np.ones(16), np.zeros(16), rate[:, language])
        )
        delta = (on - off).mean(axis=2)
        out[:, :, :, j] += (delta @ weights.T).swapaxes(1, 2) + off.sum(-1).mean(1)
    return out, rate


def validate_intervals(s):
    rng = np.random.default_rng(946101)

    def draw(n):
        return np.stack(
            [np.bincount(ids, minlength=n) for ids in rng.integers(n, size=(4096, n))]
        ).astype(float)

    histories, contexts = draw(512), draw(16)
    eq(s["mean"], s["context"].sum(-1).mean(-1))
    for j, (left, right) in enumerate(((0, 4), (1, 5), (1, 0))):
        x = s["context"][:, :, left] - s["context"][:, :, right]
        eq(s["gain"][:, :, j], x.sum(-1).mean(-1))
        for idx in np.ndindex(2, 4):
            samples = ((histories @ x[idx]) * contexts).sum(1) / 512
            close(np.percentile(samples, [2.5, 97.5]), s["ci"][idx][j])


def check_decisions(s):
    passed = (s["gain"] >= 8) & (s["ci"][..., 0] > 0)
    eq(s["selective"], passed[..., :2])
    eq(s["improved"], passed[..., 2] & (s["accuracy"][:, 1:] >= s["accuracy"][:, :1]))


def report():
    import rtm_repair_memodaytailselect_fit as m

    train = _labels(pair.focus.read(9267)["train_index"], 926701)
    facts = _labels(pair.read(9482)["index"], 948201).reshape(16, 16, 2)
    truth = pair.read(9483)["truth"]
    tick = pair.read(9490)["tick"][0, 0, :, :, 1]
    scores = pair.read(9489)["scores"]
    original = gate.read(9498)["margin"]
    fit, policy, s = map(m.read, (9514, 9515, 9516))
    eq(original, policy["margin"][:, 0])
    gradients, errors = [], []
    for i in range(2):

        def both(n):
            raw = pair.read(n)
            return np.concatenate((raw["x"], raw["h"]), axis=-1)

        grad, err = certify(
            both(9484 + i), train, heads(fit, i), both(9487 + i), policy["margin"][i, 1]
        )
        gradients.append(grad)
        errors.append(err)
        control = reconstruct(scores[i], np.ones((16, 16), bool))
        opened = control[[0, 3, 4, 5]] > 0
        closed = scores[i, 6, 4] > 0
        eq(policy["opened"][i], opened)
        eq(policy["closed"][i], closed)
        selected = policy["margin"][i] > 0
        eq(
            s["accuracy"][i],
            (selected == (facts[..., 0] != facts[..., 1])).mean((1, 2)),
        )
        expected, rate = aggregate(opened, closed, selected, facts, truth, tick)
        eq(s["context"][i], expected)
        eq(s["rate"][i], rate)
    eq(
        s["context"][:, :, 0],
        np.take(gate.read(9499)["context"][:, 0, 0], [0, 3, 4, 5], axis=1),
    )
    validate_intervals(s)
    check_decisions(s)
    return {
        "run": 9517,
        "registration": m.REG,
        "sources": [
            m.PINS[k]
            for k in (
                9267,
                *range(9482, 9486),
                *range(9487, 9491),
                9498,
                9499,
                9514,
                9515,
                9516,
            )
        ],
        "layout": "Expanded ridge gradients, sign checks, direct item counts and within-language inclusion probabilities, paired two-way intervals, selector and expansion gates.",
    }, {
        "reproduced": np.asarray(True),
        "gradient": np.asarray(gradients),
        "marginError": np.asarray(errors),
        "selective": s["selective"],
        "improved": s["improved"],
    }


if __name__ == "__main__":
    import rtm_repair_memodaytailselect_fit as m

    m.io.save(m.file(9517, "verify"), *report())
