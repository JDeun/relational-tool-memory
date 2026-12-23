"""R9183. Paired policies with unchanged truth during evidence corruption."""

import numpy as np
import rtm_repair_memodayresidualsign_data as data


def grade(policy, labels, raw):
    for key, shape in (("errors", (32, 5)), ("check", (3,))):
        if raw[key].shape != shape or not (np.abs(raw[key]) <= 1e-4).all():
            raise ValueError("Invalid branch checks")
    scores = policy["scores"]
    pred = policy["pred"]
    truth = (2 * labels.astype(int) - 1) * policy["direction"][0, :, :, None] > 0
    correct = pred == truth
    by = correct.reshape(3, 12, 2, 32, 8).sum((2, 4))
    paired = correct.all(2).reshape(3, 12, 32, 8).sum(-1)
    both = paired.sum(-1)
    same = (pred[:, :, 0] == pred[:, :, 1]).sum((-2, -1))
    hits = by.sum(-1)
    draw = np.random.default_rng(918305).integers(32, size=(4096, 32))

    def interval(values):
        return np.quantile(values[..., draw].sum(-1), [0.025, 0.975], axis=-1).T

    ci = interval(by[0, :1] - by[0])
    pair_ci = interval(paired[0, 0] - paired[0, 3])
    general = raw["general"]
    stable = (
        general.shape == (24, 3)
        and np.isfinite(general).all()
        and not general[:, 0].any()
        and np.array_equal(general[:, 1], general[:, 2])
        and np.array_equal(scores[0], scores[2])
    )
    maximum = np.array(
        [np.max(np.abs(scores[:, i] - scores[:, j])) for i, j in ((0, 10), (2, 11))]
    )
    mismatch = np.array(
        [(pred[:, i] != pred[:, j]).sum() for i, j in ((0, 10), (2, 11))]
    )
    valid = stable and (maximum <= 1e-4).all() and not mismatch.any()
    useful = (
        valid
        and hits[0, 0] >= hits[0, 1] + 80
        and both[0, 0] >= 192
        and hits[0, 0] >= hits[0, 5] - 4
    )
    improved = valid and both[0, 0] >= both[0, 3] + 16 and pair_ci[0] > 0
    controls = [1, 4, 5, 6, 7, 8, 10]
    unique = (
        valid
        and (hits[0, 0] >= hits[0, controls] + 8).all()
        and (ci[controls, 0] > 0).all()
    )
    return {
        "hits": hits,
        "same": same,
        "both": both,
        "pairCI": pair_ci,
        "ci": ci,
        "mismatch": mismatch,
        "maxError": maximum,
        "stable": np.asarray(stable),
        "useful": np.asarray(useful),
        "improved": np.asarray(improved),
        "unique": np.asarray(unique),
    }


def report():
    return {
        "run": 9183,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9178, 9181, 9182)],
        "arms": data.ARMS,
        "seed": 918305,
        "layout": "Hits and same or both by evidence phase. Intervals: centered hit gain vs each arm, and both-correct gain vs query. All controls compared in all phases. Improved measures paired gain, useful includes direct16 proximity, unique requires even the matched external control.",
    }, grade(data.read(9182), data.labels(), data.read(9181))


if __name__ == "__main__":
    data.io.save(data.file(9183, "score"), *report())
