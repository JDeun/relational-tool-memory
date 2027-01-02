"""R9170. Count paired actions by site for each posterior in the frozen tables."""

import numpy as np
import rtm_repair_memodaycrossdemand_data as data


def site_counts(p, levels, panel, plain, erased, bits):
    """Each site has two languages x four report pairs x two opposite tenants."""
    if (
        panel.shape != (2, 3, 3, 2, 64, 4)
        or plain.shape != (2, 64, 4, 2)
        or erased.shape != (2, 64, 4)
        or bits.shape != (64, 4, 2)
        or not np.isfinite(plain).all()
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("Invalid source panel")
    y = bits.reshape(32, 8, 2)
    same = y[:, :, 0] == y[:, :, 1]
    if not (same.sum(1) == 4).all():
        raise ValueError("Expected four agreeing report pairs per site")
    bank = panel.transpose(2, 4, 5, 3, 0, 1).reshape(3, 32, 8, 2, 2, 3)
    raw = plain.astype(float).transpose(1, 2, 3, 0).reshape(32, 8, 2, 2)
    off = erased.transpose(1, 2, 0).reshape(32, 8, 1, 2, 1)
    # Group by posterior before evaluating to avoid a large request tensor.
    result = np.empty((len(p), 2, 32, 2, 6, 2), np.int8)
    for start in range(0, len(p), 32):
        block = slice(start, start + 32)
        prob = p[block]
        level = data.discretize(prob, levels)
        selected = bank[level]
        fixed = np.broadcast_to(
            bank[levels.argmax(), :, :, :, :, 0:1], selected[..., :1].shape
        )
        pair = np.concatenate([selected, fixed], axis=-1)
        decision = np.round(prob, 12) > 0.5
        pair[decision] = pair[decision, :, :, ::-1]
        # No rounding in the additional continuous posterior mixture.
        r = prob[:, None, None, None, None]
        blend = ((1 - r) * raw + r * raw[:, :, ::-1]) > 0
        pred = np.concatenate(
            [pair, np.broadcast_to(off, pair[..., :1].shape), blend[..., None]], axis=-1
        )
        for change, truth in enumerate((y, y[:, :, ::-1])):
            correct = pred == truth[..., None, None]
            for g, mask in enumerate((same, ~same)):
                result[block, change, ..., g] = (
                    correct & mask[None, :, :, None, None, None]
                ).sum(axis=(2, 3))
    return result


def score(obs, bins, initial, after, panels):
    levels = bins["levels"]
    if bins["bins"].shape != (64, 4, 64, 5, 32):
        raise ValueError("Missing policy levels")
    probs = np.unique(np.r_[initial.ravel(), after.ravel()])
    probs = probs[(probs >= 0) & (probs <= 1)]
    table = site_counts(probs, levels, *panels)
    hits = np.empty((64, 4, 5, 2, 6, 2))
    sample = np.empty_like(hits)
    for i in range(64):
        p = data.probabilities(obs, initial, after, i)
        q = np.searchsorted(probs, p)
        if not np.array_equal(probs[q], p) or not np.array_equal(
            data.discretize(p, levels), bins["bins"][i]
        ):
            raise ValueError("Inconsistent posterior indexing")
        weight = obs["weight"][i, 0] / 2
        if weight.sum() != 32 or not (weight > 0).all():
            raise ValueError("Invalid demand weights")
        change = obs["change"][i].astype(int)
        count = table[q, change[:, :, None, :], np.arange(32)]
        weighted = np.einsum("ijklmno,l->ijkmno", count, weight)
        hits[i] = weighted.mean(axis=1)
        sample[i] = weighted[:, i]
    return hits, sample


def grade(hits):
    primary = hits[:, :3].mean(axis=1)
    total = primary.sum(-1)
    focus = total[:, 2, :, 0]
    deltas = np.stack(
        [
            focus - total[:, 1, :, 0],
            *[focus - total[:, 2, :, k] for k in (3, 1, 2, 4, 5)],
            focus - total[:, 0, :, 0],
        ],
        axis=-1,
    )
    point = deltas.mean(0)
    draw = np.random.default_rng(917005).integers(64, size=(4096, 64))
    ci = np.moveaxis(np.quantile(deltas[draw].mean(1), [0.025, 0.975], axis=0), 0, -1)
    agree = primary[:, 2, :, :, 0].mean(0)
    strong = agree[:, :1] - agree[:, [1, 2, 4, 5]]
    lower = ci[..., 0] > 0
    passed = np.column_stack(
        [
            (point[:, 0] >= 1) & lower[:, 0],
            (point[:, 1] >= 1) & lower[:, 1],
            ((point[:, 2:6] >= 4) & lower[:, 2:6] & (strong >= -1)).all(1),
        ]
    )
    return {
        "point": point,
        "ci": ci,
        "passed": passed,
        "agreeGap": strong,
        "primary": primary.mean(0),
        "twoExceptions": hits[:, 3].mean(0),
    }


def report():
    inp = data.impact.read(8934)
    panels = (
        data.impact.read(8938)["pred"],
        inp["plain"],
        data.anchor.read(8931)["pred"][:, 5],
        data.anchor.layout()[0],
    )
    hits, sample = score(
        data.demand.read(9163),
        data.read(9169),
        data.ninth.table.read(9128)["posterior"],
        data.ninth.read(9134)["after"],
        panels,
    )
    return {
        "run": 9170,
        "registration": data.REG,
        "sources": [
            data.PINS[k] for k in (8927, 8931, 8934, 8938, 9128, 9134, 9163, 9169)
        ],
        "seed": 917005,
        "policies": data.demand.ARMS,
        "models": data.anchor.MODELS,
        "readers": data.READERS,
        "layout": "Paired replays per history, regime, policy, model, reader, agreeing/disagreeing pairs. 512 weighted actions. Mean of 64 maps and separate map i for history i. Primary deltas by model: internal over uniform, fixed highest, selected, late, erased, continuous, then stop. Two exceptions separate. Tests for demand, confidence, unique internal gain.",
    }, {"hits": hits, "sample": sample} | grade(hits)


if __name__ == "__main__":
    data.io.save(data.file(9170, "score"), *report())
