"""R6492. Compare training question holdouts and non-deployable paired scores."""

import numpy as np
import rtm_repair_contrastive_score as new

b = new.b
fit = new.fit
io = b.io
PINS = b.PINS
DEST = b.file(6492, "pair")


def crossfit(parts, ix, fold):
    y = np.full((len(fit.WEIGHT), 2, ix.shape[1]), np.nan)
    for j in np.unique(fold):
        held = fold == j
        values, _ = fit.solve(parts, ix[:, ~held])
        y[:, :, held] = values[:, ix[:, held]]
    if not np.isfinite(y).all():
        raise ValueError("Missing held training prediction")
    return y


def report():
    a = io.load(b.p.data.DEST, PINS[6480])
    ix, fold = fit.pairs(a)
    z = io.load(fit.DEST, PINS[6490])
    k = io.load(new.v.score.DEST, PINS[6484])
    oof = np.stack([crossfit(fit.parts(m, a), ix, fold) for m in range(2)])
    test = z["scores"][:, :, k["ix"]]

    def paired(x):
        return 0.5 + 0.5 * np.sign(x[:, :, 0] - x[:, :, 1])

    rank = paired(test)
    # In this diagnostic a pair solves both requests iff the ordering is right.
    conditional = np.stack([rank, 1.0 - rank], 2)
    _, u, sign, _ = new.v.inputs()
    lit = new.v.summarize(sign, k["off"], u["topic"])
    alternate = new.v.evaluate(conditional, u["tickets"], lit, k["off"], u["topic"])[
        :, : len(fit.WEIGHT), :, 0
    ]
    return {
        "run": 6492,
        "registration": b.REG,
        "sources": [
            PINS[n]
            for n in (
                6429,
                6430,
                6441,
                6462,
                6463,
                6464,
                6466,
                6469,
                6470,
                6480,
                6481,
                6482,
                6484,
                6490,
            )
        ],
        "layout": "Training OOF grouped by question pair (four tickets). R6480 paired diagnostic uses both hidden scores available simultaneously. It receives no task labels as input to the higher score rule. Ties split evenly.",
    }, {
        "oof": oof,
        "devRate": new.v.score.rates(oof > 0),
        "devRank": paired(oof).mean(-1),
        "testRank": rank.mean(-1),
        "pairedOutcome": alternate,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
