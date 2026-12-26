"""R9726. Interleave two evaluations and one packed evaluation."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayconfirmradius_data as prev
from rtm_prefix_locks import PINS

REG = "ad1db719fa5516c79465c30ad06e99de386a911c"
NAMES = ("data", "qwen", "gemma", "seal", "score", "verify")
TIMED = tuple(p + "_" + k for p in ("separate", "batched") for k in prev.TIMED[:4])


def file(n, label):
    if n not in range(9726, 9732) or label != NAMES[n - 9726]:
        raise ValueError("Invalid batch stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayoddbatch-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9726]), PINS[n])


def meta(n, sources, layout, **extra):
    return dict(
        run=n,
        registration=REG,
        sources=[PINS[k] for k in sources],
        layout=layout,
        **extra,
    )


def report():
    steps = prev.read(9718)["steps"]
    rng = np.random.default_rng(972601)
    order = (
        np.stack([rng.permutation(8) for _ in range(640)])
        .reshape(5, 4, 32, 8)
        .astype(np.uint8)
    )
    return meta(
        9726,
        [9718],
        "Shared schedule. Separate then packed arm indices, evaluated in random order.",
        seed=972601,
        arms=TIMED,
    ), {"steps": steps, "order": order}


if __name__ == "__main__":
    io.save(file(9726, "data"), *report())
