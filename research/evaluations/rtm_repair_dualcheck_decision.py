"""R6856. Paired tests of the priority reader and adaptive transition predictor."""

import numpy as np
import rtm_repair_dualcheck_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6856, "decision")
SEED = 685103


def margins(group):
    if group.shape[-2:] != (6, 5):
        raise ValueError("Expected six readers and five checking policies")
    return group[..., 0, 0] - group[..., 1:, :].max((-2, -1))


def resample(delta, draw):
    if delta.shape[-1] != 24 or draw.shape != (10000, 24) or (draw.sum(-1) != 24).any():
        raise ValueError("Bad bootstrap")
    values = (draw @ delta.reshape(-1, 24).T / 24).reshape(len(draw), *delta.shape[:-1])
    return np.quantile(values.min(-1), [0.025, 0.975], axis=0)


def summarize(score, policy):
    pairs = score["pairs"]
    if (
        not score["restored"]
        or pairs.shape != (6, 2, 2, 2)
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(48))
    ):
        raise ValueError("Invalid pairing or correction")
    ids = pairs.transpose(1, 0, 2, 3).reshape(2, 12, 2)
    priority = score["priority"]
    np.testing.assert_array_equal(priority[pairs], np.broadcast_to([0, 1], pairs.shape))
    weights = np.where(priority[:, None, None] == np.arange(2), 0.8, 0.2)

    def utility(hit):
        if not np.isin(hit, [0, 1]).all() or hit.shape[-3:] != (48, 64, 2):
            raise ValueError("Invalid matches")
        return (hit * weights).sum(-1).mean(-1)

    a = utility(score["hit"])
    wrong = utility(score["wrongHit"]).mean(-1)
    skip = utility(score["skipHit"]).mean(-1)
    if a.shape != (2, 4, 2, 6, 5, 48):
        raise ValueError("Wrong check grid")
    pair = a[..., ids].mean(-1)
    bycase = pair.mean((-1, -2))
    language = pair.mean((1, -1)).transpose(0, 4, 1, 2, 3)
    rate = bycase.mean(1)
    guard_case = margins(bycase)
    guard_language = margins(language)
    gap = margins(rate)
    avg = pair.mean(1).reshape(2, 2, 6, 5, 24)
    delta = avg[:, :, 0, 0, None, :] - avg[:, :, 1:].reshape(2, 2, 25, 24)
    np.testing.assert_allclose(delta.mean(-1).min(-1), gap, atol=1e-12)
    changed = pair[:, 2, :, 0, :3].reshape(2, 2, 3, 24)
    recent = changed[:, :, :1] - changed[:, :, 1:]
    recent_gap = recent.mean(-1).min(-1)
    draw = (
        np.random.default_rng(SEED)
        .multinomial(12, np.full(12, 1 / 12), size=(10000, 2))
        .reshape(-1, 24)
    )
    band = resample(delta, draw)
    recent_band = resample(recent, draw)
    primary = (
        (gap >= 0.01 - 1e-12)
        & (band[0] > 0)
        & (guard_case.min(1) >= -0.01 - 1e-12)
        & (guard_language.min(1) >= -0.01 - 1e-12)
    )
    aux = (recent_gap >= 0.005 - 1e-12) & (recent_band[0] > 0)
    gain = rate[:, :, 0, 0] - skip.mean(1)[:, None]
    compare = bycase[:, :, :, 0, 0] - bycase[:, :, :, 0, 1]
    actions = policy["select"]
    if actions.shape != (2, 4, 2, 6, 5, 48, 64):
        raise ValueError("Mismatched action grid")
    secondary = score["otherHit"].mean((-2, -1))
    attention = (actions == priority[:, None]).mean((-2, -1))
    # Checked axis always correct. Separate the remaining task from the purchased answer.
    np.testing.assert_allclose(
        0.5 + 0.5 * secondary, score["hit"].mean((-3, -2, -1)), rtol=0, atol=1e-12
    )
    return {
        "rate": rate,
        "byCase": bycase,
        "language": language,
        "best": rate[:, :, 1:].reshape(2, 2, 25).argmax(-1),
        "wrong": wrong,
        "skip": skip,
        "gain": gain,
        "otherHit": secondary,
        "priorityChecked": attention,
        "gap": gap,
        "interval": band,
        "caseGuard": guard_case,
        "languageGuard": guard_language,
        "recentGap": recent_gap,
        "recentInterval": recent_band,
        "passed": primary,
        "recentPassed": aux,
        "screen": np.asarray(primary.all()),
        "secondaryPass": np.asarray(aux.all()),
        "predictions": np.stack(
            (compare[:, 0] < 0, compare[:, 2] > 0, gain >= 0.05 - 1e-12), -1
        ),
    }


def report():
    score = io.load(src.file(6855, "score"), PINS[6855])
    policy = io.load(src.file(6853, "aligned"), PINS[6853])
    return {
        "run": 6856,
        "registration": REG,
        "sources": [PINS[n] for n in (6853, 6854, 6855)],
        "models": src.MODELS,
        "readers": src.READERS,
        "methods": src.METHODS,
        "scenarios": src.SCENARIOS,
        "seed": SEED,
        "layout": "Weighted target matches by panel, model, reader and method. Conditional tables insert scenario or language immediately after panel. Best indexes reader 1+i//5 and method i%5. OtherHit is the unpurchased target. Bands are paired by opposite requests with control reselection. Secondary test compares recent-switch adaptation to full and last four.",
    }, summarize(score, policy)


if __name__ == "__main__":
    io.save(DEST, *report())
