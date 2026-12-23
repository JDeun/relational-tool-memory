"""R8664. Freeze intervention locations using only verified history and visible changes."""

import numpy as np

SEED = 866402
ARMS = ("risk", "stale", "random", "randomUseful", "priority", "bayes")
SHAPE = (2, 512, 8)


def _binary(x, width):
    x = np.asarray(x)
    if (
        x.shape != (*SHAPE, width)
        or x.dtype != np.int64
        or not np.all((x == 0) | (x == 1))
    ):
        raise ValueError("Expected a complete binary int64 observation panel")
    return x


def _first_two(priority, allowed):
    """Take at most two eligible rows per batch, smallest key first."""
    order = np.argsort(np.where(allowed, priority, np.inf), axis=-1, kind="stable")
    chosen = np.zeros_like(allowed)
    np.put_along_axis(chosen, order[..., :2], True, axis=-1)
    return chosen & allowed


def _bayes(k):
    """Equal prior odds over the two historical change rates, ignoring regime."""
    low = 0.05**k * 0.95 ** (16 - k)
    high = 0.45**k * 0.55 ** (16 - k)
    return (0.05 * low + 0.45 * high) / (low + high)


def masks(history, changes):
    """Choose additional carrier probes before seeing their replies."""
    history, changes = _binary(history, 17), _binary(changes, 2)
    k = np.count_nonzero(history[..., 1:] != history[..., :-1], axis=-1)
    useful = changes[..., 0] != changes[..., 1]
    risk = (k + 1) / 18
    shuffle = np.random.default_rng(SEED).random(SHAPE)
    # Both posterior means increase with k. Rank by integer counts to keep
    # distinct near-saturated Bayesian risks from becoming floating-point ties.
    return np.stack(
        (
            _first_two(-k, useful & (risk > 0.2)),
            np.zeros_like(useful),
            _first_two(shuffle, np.ones_like(useful)),
            _first_two(shuffle, useful),
            _first_two(-k, useful),
            _first_two(-k, useful & (_bayes(k) > 0.2)),
        )
    )


def report():
    import rtm_repair_memodayhazard_data as data
    from rtm_repair_memodayhazard_service import generate

    public, _ = generate(data.SEED)
    chosen = masks(public["history"], public["changes"])
    return {
        "run": 8664,
        "registration": data.REG,
        "sources": [],
        "seed": data.SEED,
        "randomSeed": SEED,
        "arms": ARMS,
        "layout": "Two environments of 512 batches, eight requests per batch. Freeze at most two probes per batch per policy before any replies.",
    }, {**public, "mask": chosen}


if __name__ == "__main__":
    import rtm_repair_memodayhazard_data as data

    data.io.save(data.file(8664, "policy"), *report())
