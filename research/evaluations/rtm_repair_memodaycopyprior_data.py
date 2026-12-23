"""R9463. Historical duplicate checks and five paired cache dependence laws."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaytwincache_data as twin
from rtm_prefix_locks import PINS

REG = "38e2268bbab6634dd6037c89fb070cef1bb3b3b0"
NAMES = ["data", "measure", "policy", "score", "verify"]
POLICIES = ("independent", "first", "uniform", "full", "half")
WORLDS = ("stable", "reverse", "mid", "shared", "independent")


def file(n, label):
    if n not in range(9463, 9468) or label != NAMES[n - 9463]:
        raise ValueError("Unexpected copy-prior stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycopyprior-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9463]), PINS[n])


def _past(old, rate, rng):
    # Select one site before seeing either response. Each duplicate pair has
    # its own independent regime, physical change and pair of cache errors.
    sites = rng.integers(32, size=old.shape, dtype=np.int8)
    regime = rng.integers(2, size=old.shape)
    change = rng.integers(32, size=old.shape) < np.where(regime, 12, 1)
    error = rng.integers(32, size=(*old.shape, 2)) < np.where(regime, 1, 12)[..., None]
    copy = rng.random(old.shape) < rate[:, None]
    error[..., 1] = np.where(copy, error[..., 0], error[..., 1])
    base = np.take_along_axis(old, sites, axis=1)
    replies = base[..., None] * np.where(change[..., None] ^ error, -1, 1)
    return sites, replies.astype(np.int8)


def generate(route, seed, count=512):
    current, duplicate = np.random.SeedSequence(seed).spawn(2)
    data = twin.generate(route, current, count)
    rng = np.random.default_rng(duplicate)
    rate = rng.choice([0.125, 0.875], size=count)
    sites, history = _past(data["old"], rate, rng)

    # All worlds use the very same current twin observations and one uniform
    # draw per site. Only the copy threshold changes between worlds.
    rho = np.empty((count, len(WORLDS)), dtype=np.float64)
    rho[:, 0], rho[:, 1] = rate, 1 - rate
    rho[:, 2:] = (0.5, 1.0, 0.0)
    copies = rng.random((count, 1, 32)) < rho[:, :, None]
    first, second = data.pop("cache")[:, 0].transpose(2, 0, 1, 3)
    cache = np.empty((count, len(WORLDS), 2, 2, 32), dtype=np.int8)
    cache[:, :, :, 0] = first[:, None]
    cache[:, :, :, 1] = np.where(copies[:, :, None], first[:, None], second[:, None])
    return data | {
        "cache": cache,
        "rho": rho,
        "historySite": sites,
        "history": history,
    }


def report():
    import rtm_repair_memodayscalelog_data as h

    return {
        "run": 9463,
        "registration": REG,
        "sources": [PINS[9329]],
        "seed": 946301,
        "worlds": WORLDS,
        "layout": (
            "SeedSequence child 0 generates fresh R9453-style twin histories. "
            "Child 1 draws the past rate, historical checks and current copy uniforms. "
            "historySite gives one uniform address with replacement per past check. "
            "history contains both signed replies in that check's independent regime. "
            "cache axes: history, world, current twin, replica, address. Current "
            "copy uniforms are shared across worlds and twins. rho is the per-site "
            "copy probability by history and world, for evaluation only."
        ),
    }, generate(h.read(9329)["route"], 946301)


if __name__ == "__main__":
    io.save(file(9463, "data"), *report())
