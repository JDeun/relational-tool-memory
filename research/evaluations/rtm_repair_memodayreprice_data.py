"""R9673. Fix the repeated-evidence schedule on the first partial history."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaytrustscale_data as prev
from rtm_prefix_locks import PINS

REG = "b71064244c82bac7d891feb177597043d8b63ada"
TIMED = ("adaptive", "learnedX", "learnedZ")
NAMES = ("data", "qwen", "gemma", "seal", "score", "verify")


def file(n, label):
    if n not in range(9673, 9679) or label != NAMES[n - 9673]:
        raise ValueError("Unknown fixed-prefix stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayreprice-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9673]), PINS[n])


def meta(n, sources, layout, **extra):
    return dict(
        run=n,
        registration=REG,
        sources=[PINS[k] for k in sources],
        layout=layout,
        **extra,
    )


def plan(ix):
    s = np.arange(32)
    if ix.shape != (6, 512, 3, 2, 4, 32) or ix.dtype != np.uint8 or ix.max() > 26:
        raise ValueError("Expected six fixed posterior rules")
    steps = ix[0, 0, 1, s // 16, :, s].T.copy()
    if not np.array_equal(steps[:2], steps[2:]):
        raise ValueError("Unrestored source or bank")
    rng = np.random.default_rng(967301)

    def order(shape):
        return (
            np.stack([rng.permutation(shape[-1]) for _ in np.ndindex(shape[:-1])])
            .reshape(shape)
            .astype(np.uint8)
        )

    return {
        "steps": steps,
        "buildOrder": order((5, 16, 3)),
        "order": order((5, 4, 32, 6)),
    }


def report():
    return meta(
        9673,
        [9659],
        "Fixed input replay on the first partially replicated history. Time each fresh bank score and the clone of a stored score, matched by item.",
        seed=967301,
        arms=TIMED,
    ), plan(prev.read(9659)["indices"])


if __name__ == "__main__":
    io.save(file(9673, "data"), *report())
