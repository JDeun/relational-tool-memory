"""R5808. Export only shuffled diagnostics and order-balanced requests for language probes."""

import numpy as np
import rtm_failure_log_ceiling as prior
import rtm_regex_alert as io

REG = "f4858f4f090c783fcf984d37d822111ec047ae84"
SOURCE = "87795fc7a5ca281e4494ef71c71b496bfb979c4fcbeb7468e0058d3dfc854bdc"
DEST = io.ROOT / "rtm-autoresearch-5808-failure-log-prompts.json"
OPTIONS = (
    "Strict validation rejected the first input.",
    "The first input was accepted and a later operation failed.",
)
SEED = 580801


def prompt(message, reverse):
    first, last = OPTIONS[:: (-1 if reverse else 1)]
    return (
        "A program processes a file in two steps. Under strict settings the first step rejects the input. "
        "Under permissive settings it accepts the input but the next step fails. "
        "The first error reported was:\n"
        + message
        + "\nWhich happened?\nA. "
        + first
        + "\nB. "
        + last
        + "\nAnswer A or B.\nAnswer:"
    )


def order():
    return np.random.Generator(np.random.PCG64(SEED)).permutation(16)


def report():
    v = io.load(prior.DEST, SOURCE)
    messages = v["messages"].reshape(-1)[order()]
    if len(set(messages)) != 16:
        raise ValueError("Expected unique diagnostic texts")
    prompts = np.array([[prompt(m, r) for r in (False, True)] for m in messages])
    return (
        {
            "run": 5808,
            "registration": REG,
            "source": SOURCE,
            "axes": "prompts=shuffled diagnostic,option order; unpadded batches of equal token length with up to eight rows",
        },
        {"messages": messages, "prompts": prompts},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
