"""R6680. Cross out the wording and tool independently under matched text harm."""

import numpy as np
import rtm_repair_crossbody_score as score
from rtm_repair_orderprobe_expanded import solve

data = score.data
PINS = data.PINS
io = data.io
DEST = data.file(6680, "frontier")
SUBSETS = (
    "novel",
    "original",
    "classified",
    "noEnglishSort",
    "noPygments",
    "neither",
    "sortOnly",
    "sortWithoutPygments",
    "otherEnglish",
    "otherEnglishWithoutPygments",
)
STRENGTH = np.arange(41) / 20


def subsets(lang, family):
    if (
        lang.shape != (48,)
        or family.shape != (48,)
        or not np.isin(lang, [0, 1]).all()
        or not np.isin(family, np.arange(6)).all()
    ):
        raise ValueError("Invalid ticket keys")
    i = np.arange(18)[:, None]
    old = np.broadcast_to(i < 6, (18, 48))
    english = old & (lang == 0)
    sort = english & (i == 4)
    p = family == 4
    other = english & ~sort
    keep = np.stack(
        [
            np.broadcast_to(i >= 14, old.shape),
            old,
            np.broadcast_to((i >= 6) & (i < 14), old.shape),
            old & ~sort,
            old & ~p,
            old & ~sort & ~p,
            sort,
            sort & ~p,
            other,
            other & ~p,
        ]
    )
    np.testing.assert_array_equal(
        keep.sum((1, 2)), [192, 288, 384, 264, 240, 220, 24, 20, 120, 100]
    )
    return keep


def points(margin, active, edge, truth, select):
    # One model, seed and environment. The margin retains style, role, ticket and path.
    if (
        margin.shape != (7, 18, 2, 48, 16)
        or active.shape != (18, 2, 48)
        or active.dtype.kind != "b"
    ):
        raise ValueError("Invalid shape")
    off = margin[0]
    acted = np.where(active[..., None], margin, off)
    weight = select.astype(float) / select.sum((1, 2))[:, None, None]
    before = np.sign(off[:, 1]) == truth[..., None]

    def evaluate(choices):
        score = 0.21375 * (choices[..., 0, :, :] * edge).mean(-1)
        harm = (before & (choices[..., 1, :, :] != truth[..., None])).mean(-1)
        return np.stack(
            [
                0.61375 + np.einsum("bst,hst->bh", weight, score),
                np.einsum("bst,hst->bh", weight, harm),
            ],
            -1,
        )

    direct = []
    for row in acted[2:6]:
        x = off + STRENGTH[:, None, None, None, None] * (row - off)
        x[20] = row
        direct.append(evaluate(np.sign(x)))
    menu = np.stack(direct, 1)
    primary = evaluate(np.sign(acted))
    np.testing.assert_allclose(menu[:, :, 20], primary[:, 2:6], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        menu[:, :, 0],
        np.broadcast_to(primary[:, :1], menu[:, :, 0].shape),
        rtol=0,
        atol=1e-12,
    )
    return primary, menu


def report():
    a = io.load(data.DEST, PINS[6672])
    edge, truth, _ = score.targets(a)
    active = io.load(score.policy.DEST, PINS[6677])["active"]
    reference = io.load(score.DEST, PINS[6678])["fresh"]
    keep = subsets(a["language"], a["family"])
    output = np.empty((2, 2, 4, 2, len(keep), 7, 2))
    menus = np.empty((*output.shape[:-2], 4, 41, 2))
    for m, name in enumerate(data.NAMES):
        v = io.load(data.file(6675 + m, "apply-" + name), PINS[6675 + m])["margin"]
        gate = active[m, 1].copy()
        gate[14:] = active[m, 0, 14:]
        for s, c, g in np.ndindex(2, 4, 2):
            cell = m, s, c, g
            output[cell], menus[cell] = points(
                v[s, ..., c, g, :], gate, edge[:, c, g], truth, keep
            )
    np.testing.assert_allclose(
        output[..., 0, :, :],
        reference[:, :, 0, :, :, :, :2].transpose(0, 1, 3, 4, 2, 5),
        rtol=0,
        atol=1e-12,
    )
    candidate = output[..., 1, :]
    cert = np.empty((*candidate.shape[:-1], 2, 7))
    for key in np.ndindex(*candidate.shape[:-1]):
        for j, cap in enumerate((candidate[key][1], 0.01)):
            cert[(*key, j)] = solve(menus[key].reshape(-1, 2), cap)
    gap = candidate[..., 0, None] - cert[..., 0]
    return {
        "run": 6680,
        "registration": data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[n] for n in (*score.SOURCE, 6678)],
        "subsets": SUBSETS,
        "layout": "Model, seed, condition, population, subset. History gate on novel questions, order gate otherwise. Menu of four direct heads by 41 common multipliers with recovery and text loss. Certificates for observed loss and one percent, each with value, endpoints, second weight, dual price, actual loss and upper bound. One-percent result only interpretable where eligible.",
    }, {
        "select": keep,
        "strength": STRENGTH,
        "point": output,
        "menu": menus,
        "certificate": cert,
        "gap": gap,
        "eligible": candidate[..., 1] <= 0.01 + 1e-12,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
