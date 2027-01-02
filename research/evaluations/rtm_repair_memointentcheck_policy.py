"""R7795. Prioritize one past-input execution without viewing the active version."""

import numpy as np
import rtm_repair_memoeditmap_data as base
import rtm_repair_memointentmix_policy as mix
from rtm_repair_memodepend_policy import execute

io, PINS = base.io, base.PINS
REG = "42b55625ebdf85095b13b8f57cb54de6b7c32393"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memointentcheck-{label}.json"


DEST = file(7795, "policy")
NEXT = np.roll(np.arange(64).reshape(16, 4), -1, axis=1).ravel()


def priority(m):
    if m.shape != (2, 64, 2, 2, 6) or not np.isfinite(m).all():
        raise ValueError("Expected calibrated logits")
    left = np.abs(m[:, :, :, :, None, :])
    right = np.abs(m[:, NEXT, :, None, :, :])
    return np.sign(right - left).astype(np.int8)


def recover(ledger, observed):
    if ledger.shape != (64, 2, 3) or observed.shape != ledger.shape:
        raise ValueError("Two histories per side required")
    np.testing.assert_array_equal(observed[:, :, 0], ledger[:, :, 0])
    exact = observed[:, :, 1:, None] == ledger[:, :, None, 1:]
    if not (exact.sum(-1) == 1).all() or not (exact.sum(-2) == 1).all():
        raise ValueError("Cannot recover active version from rerun")
    return exact.argmax(-1)


def report():
    m = io.load(mix.DEST, PINS[7792])["margins"]
    order = priority(m)
    # These are potential observations of the old input, never routing features.
    ledger = io.load(base.DEST, PINS[7771])["runs"][:, :, 0]
    checked = execute(base.factories())
    version = recover(ledger, checked)
    np.testing.assert_array_equal(version, np.broadcast_to([0, 1], version.shape))
    return {
        "run": 7795,
        "registration": REG,
        "sources": [PINS[7771], PINS[7792]],
        "layout": "Order for small-margin first. 1 checks left and -1 right, zero splits. Model, pair, language, left request, right request, router. Audit trace covers both counterfactual executions.",
    }, {"order": order, "checked": checked, "version": version}


if __name__ == "__main__":
    io.save(DEST, *report())
