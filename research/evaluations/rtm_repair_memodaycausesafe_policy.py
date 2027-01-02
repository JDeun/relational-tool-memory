"""R9645. A shared-response safeguard based only on disagreements in the transcript."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS
from rtm_repair_memodaycausewrite_routes import classify
from rtm_repair_memodayresolve_policy import choose

REG = "55afb34168187273df0cad988dc4ce3dd08e8d6a"
NAMES = ("measure", "policy", "score", "verify")
ARMS = ("safe", "ordinary", "prior", "bankFallback", "sourceFallback")


def file(n, label):
    if n not in range(9644, 9648) or label != NAMES[n - 9644]:
        raise ValueError("Invalid safe update stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycausesafe-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9644]), PINS[n])


def paths(hard, cause, prior, diverse):
    if (
        any(
            v.shape != hard.shape or v.dtype != np.uint8 or v.max() > 2
            for v in (hard, cause, prior)
        )
        or diverse.shape != hard.shape
        or diverse.dtype != np.bool_
    ):
        raise ValueError("Expected aligned evidence routes")
    bank = np.where(diverse, cause, 2)
    source = np.where(diverse, hard, prior)
    return np.stack(
        (
            3 * bank + source,
            3 * cause + hard,
            6 + prior,
            3 * bank + hard,
            3 * cause + source,
        )
    )


def report():
    bank = read(9644)
    dp = choose(bank["old"], *(bank[k][..., 4, :] for k in ("site", "reply", "prob")))
    ticks, prior = dp["ticks"][[0, 2]] // 4
    cause = classify(dp["groups"])
    diverse = np.broadcast_to((dp["groups"] == 4).any(-1, keepdims=True), cause.shape)
    return {
        "run": 9645,
        "registration": REG,
        "sources": [PINS[n] for n in (9624, 9631, 9644)],
        "arms": ARMS,
        "layout": "Use R9624 and R9631 frozen scores. With no observed split between two reads at a site, use the historical direction and/or pooled coefficients. Indices equal three times bank plus source index. No ground truth or correlation flag.",
    }, {"indices": paths(ticks, cause, prior, diverse), "diverse": diverse[..., 0]}


if __name__ == "__main__":
    io.save(file(9645, "policy"), *report())
