"""R9284. Cross history and scenario resampling without treating replays as new data."""

import numpy as np
import rtm_repair_memodayfieldanswers_measure as m

READERS = [0, 1, 6, 7, 8, 9]


def fold(wrong, yes, no):
    bad = wrong.sum(2)
    return (
        np.einsum("irscf,acf->ircas", bad, no - yes)
        + wrong.shape[2] * yes.sum(-1).T[None, None, :, :, None]
    )


def rules(effect, ci):
    transfer = effect[0] >= 1 and ci[0, 0] > 0 and effect[1] >= -1
    candidate = (
        transfer
        and effect[2] >= 24
        and (ci[2:7, 0] > 0).all()
        and (effect[3:7] >= 8).all()
    )
    return {"transfer": np.asarray(transfer), "candidate": np.asarray(candidate)}


def grade(labels, policy, trace, raw):
    pred = policy["pred"][0, READERS].reshape(6, 2, 16, 2, 2, 4)
    base = raw["base"]
    truth = np.where(base[..., None] > 0, labels[..., 0], labels[..., 1]).reshape(
        2, 16, 2, 2, 4
    )
    yes = (pred == truth).sum((1, 4, 5))
    no = (pred[:, ::-1] == truth).sum((1, 4, 5))
    if (raw["restored"] != base).any():
        raise ValueError("Correction did not restore both source joins")
    flipped = (raw["sign"][..., 0, ::2] != base[0, ::2]).reshape(64, 4, 64, 5, 16, 2)
    wrong = flipped != trace["change"][:, :, :, None]
    by = fold(wrong, yes, no)
    last = fold(wrong[:, 2:3, -16:], yes, no)[:, 0]
    hits = by.sum((0, 2)) / (64 * 64)
    final = last.sum((0, 1)) / (64 * 16)
    kept, changed = by[:, 0] / 64, by[:, 1] / 64
    main = changed[..., 0, 2]
    delta = np.stack(
        [
            main - changed[..., 0, 0],
            kept[..., 0, 2] - kept[..., 0, 0],
            *(main - changed[..., j, 2] for j in range(1, 6)),
            kept[..., 0, 2] - kept[..., 0, 1],
            main - changed[..., 0, 1],
            (last[..., 0, 4] - last[..., 0, 2]) / 16,
        ],
        axis=-1,
    )
    rng = np.random.default_rng(928401)

    def draws(n):
        return np.stack(
            [np.bincount(row, minlength=n) for row in rng.integers(n, size=(4096, n))]
        )

    h = draws(64)
    c = draws(16)
    samples = np.column_stack(
        [((h @ delta[:, :, i]) * c).sum(1) / 64 for i in range(10)]
    )
    ci = np.quantile(samples, [0.025, 0.975], axis=0).T
    effect = delta.sum(1).mean(0)
    return {
        "by": by,
        "last": last,
        "hits": hits,
        "final": final,
        "effect": effect,
        "ci": ci,
        **rules(effect, ci),
    }


def report():
    return {
        "run": 9284,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9267, 9271, 9280, 9283)],
        "readers": READERS,
        "seed": 928401,
        "layout": "Correct per 512 using pinned endpoint predictions. Two vs fixed (permanent, retained), vs removal and four direct readers in permanent, vs one (retained, permanent), clipped vs two (recovery).",
    }, grade(
        m.focus.labels(m.focus.read(9267)["index"]),
        m.focus.read(9271),
        m.trial.read(9280),
        m.read(9283),
    )


if __name__ == "__main__":
    m.io.save(m.file(9284, "score"), *report())
