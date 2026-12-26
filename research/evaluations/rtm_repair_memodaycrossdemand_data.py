"""R9169. Replay recorded SQLite answers to decide which trust level to use."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayanchorread_data as anchor
import rtm_repair_memodaydemand_data as demand
import rtm_repair_memodayimpact_data as impact
import rtm_repair_memodayninth_data as ninth
from rtm_prefix_locks import PINS

REG = "a86491ca03a32ff8c270e99905028fbb9220614b"
NAMES = ("data", "score", "verify")
READERS = ("internal", "selected", "late", "alwaysHighest", "erased", "continuous")


def file(n, label):
    if n not in range(9169, 9172) or label != NAMES[n - 9169]:
        raise ValueError("Unknown inspection replay")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycrossdemand-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9169]), PINS[n])


def probabilities(obs, initial, after, i):
    """Use only publicly observed bits and ranks, never site changes or test labels."""
    code = obs["code"][i]
    replies = obs["log"][i, ..., 1]
    if not np.array_equal(code, replies @ (1 << np.arange(7, -1, -1))):
        raise ValueError("Incorrect transcript code")
    inverse = np.argsort(obs["order"][i])
    site, bit = np.moveaxis(obs["extra"][i], -1, 0)
    if not np.isin(bit, (0, 1)).all() or not ((site >= 0) & (site < 32)).all():
        raise ValueError("Invalid follow-up")
    result = np.concatenate(
        [initial[code][..., None, :], after[code[..., None], inverse[site], bit]],
        axis=2,
    )[..., inverse]
    if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        raise ValueError("Invalid posterior")
    if not np.array_equal(np.round(result, 12) > 0.5, obs["decision"][i]):
        raise ValueError("Changed source selection")
    return result


def discretize(p, levels):
    if (
        levels.shape != (3,)
        or not ((levels > 0.5) & (levels <= 1)).all()
        or np.unique(levels).size != 3
    ):
        raise ValueError("Invalid confidence levels")
    ordered = levels.argsort()
    conf = np.maximum(p, 1 - p)
    return ordered[np.abs(conf[..., None] - levels[ordered]).argmin(-1)].astype(np.int8)


def report():
    obs = demand.read(9163)
    levels = impact.read(8934)["weights"]
    initial = ninth.table.read(9128)["posterior"]
    after = ninth.read(9134)["after"]
    bins = np.stack(
        [discretize(probabilities(obs, initial, after, i), levels) for i in range(64)]
    )
    return {
        "run": 9169,
        "sources": [PINS[k] for k in (8934, 9128, 9134, 9163)],
        "registration": REG,
        "policies": demand.ARMS,
        "models": anchor.MODELS,
        "layout": "Confidence index in original R8934 order by history, regime, map, last inspection rule and site. The first policy stops at eight. Previous A/B sources are paired, sharing a change flag. No new model run.",
    }, {"levels": levels, "bins": bins}


if __name__ == "__main__":
    io.save(file(9169, "data"), *report())
