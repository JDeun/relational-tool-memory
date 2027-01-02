"""R8116. Reveal noisy readings and only four delayed corrections per stream."""

import numpy as np
import rtm_repair_memodriftpair_data as source
from rtm_repair_memodriftprobe_policy import generate as history

io, PINS = source.io, source.PINS
REG = "670587e4005a4cfd23a147ed899260f35147e71d"
SEED = 811601
POLICIES = ("adaptive", "static", "trust", "flat", "noReview", "force", "latest")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodrifttrust-{label}.json"


DEST = file(8116, "policy")


def generate(seed=SEED):
    # Keep the public flags independent of changes, interpretations, and errors.
    one, two, signal = np.random.SeedSequence(seed).spawn(3)
    a, b = history(one), history(two)
    initial = np.stack([a[0], b[0]])
    truth = np.stack([a[1], b[1]])
    rng = np.random.default_rng(signal)
    reverse = np.repeat(rng.integers(2, size=(2, 128, 1)), 24, axis=-1)
    reverse[1, :, 12:] ^= 1
    flag = rng.integers(2, size=truth.shape)
    fault = (rng.integers(16, size=truth.shape) < 1 + 6 * (flag ^ reverse)).astype(int)
    return initial, truth, reverse, flag, fault


def acquire(d, env, call):
    initial, truth, _, flag, fault = env
    archive = np.empty_like(truth)
    exact = np.empty_like(truth)
    for s, row, t in np.ndindex(truth.shape):
        i = 256 + 16 * (row // 4)
        pref = str(d["preferred"][i])
        past = int(d["keys"][i, 4 + 2 * (t % 2)])
        mode = 2 + (past ^ (int(truth[s, row, t]) >> (1 - t % 2) & 1))
        receipt = call(str(d["transport"][i]), "south", pref, mode, pref, 7)
        archive[s, row, t] = receipt
        exact[s, row, t] = past ^ int(receipt)
    review = np.full_like(truth, -1)
    review[:, :, ::6] = exact[:, :, ::6]
    return {
        "initial": initial,
        "flag": flag,
        "obs": exact ^ fault,
        "review": review,
    }, archive


def report():
    from rtm_repair_memodrifttrust_filter import infer
    from rtm_repair_memoquotaact_cases import accepts

    d = io.load(source.DEST, PINS[8104])
    public, archive = acquire(d, generate(), accepts)
    out = infer(*(public[k].copy() for k in ("initial", "obs", "flag", "review")))
    return {
        "run": 8116,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8104]],
        "policies": POLICIES,
        "layout": "Two independent panels. A public reliability flag may have opposite meanings. Each of 6144 calls is shared across seven methods. Four original readings per trajectory enter only after the associated decision.",
    }, dict(**public, archive=archive, **out)


if __name__ == "__main__":
    io.save(DEST, *report())
