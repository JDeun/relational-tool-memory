"""R8011. Collapse tool identity before optimizing which record to use."""

import numpy as np
import rtm_repair_memowitnesscal_policy as cal

io, PINS = cal.io, cal.PINS
REG = "2a281a0a34e63c67e0e7036d361b84fd6264a8aa"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memowitnessbound-{label}.json"


DEST = file(8011, "policy")


def collapse(ep, w):
    if (
        ep.shape != (2, 3, 64, 2, 2, 2, 2, 2, 8)
        or w.shape != (64, 2, 2, 2, 2)
        or not np.isin(ep, [-1, 0, 1]).all()
        or not np.isin(w, [-1, 0, 1]).all()
    ):
        raise ValueError("Malformed endpoints")
    # For version flips the credit contrast for truth zero is half the
    # vote difference. For truth one it changes sign. Unchanged has no gain.
    delta = (ep[..., 1, :].astype(float) - ep[..., 0, :]) / 2
    return np.einsum("mptohbsr,tohbsc->mphbscr", delta, np.eye(3)[w + 1]) / 128


def report():
    x = io.load(cal.DEST, PINS[8008])
    return {
        "run": 8011,
        "registration": REG,
        "sources": [PINS[8008]],
        "layout": "Model, profile, original versions, slot, witness code, reader. Half vote difference summed over the tools and orders in the witness class divided by 128. No query or tool identities retained.",
    }, {"contrast": collapse(x["endpoints"], x["witness"])}


if __name__ == "__main__":
    io.save(DEST, *report())
