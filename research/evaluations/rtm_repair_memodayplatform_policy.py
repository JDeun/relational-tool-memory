"""R8830. Lock diagnostic platform predictions under three observation regimes."""

import numpy as np
import rtm_repair_memodayplatform_data as data
from rtm_repair_memodayonestate_policy import _choose
from rtm_repair_memodaypush_policy import freeze as read_branches

METHODS = (
    "direct",
    "checked",
    "uniform",
    "consensus",
    "explicitConsensus",
    "offConsensus",
    "allCopy",
    "allPair",
)


def decode(scores, math_scores, allowed):
    """Read both directions without the routing decisions or tool-to-digit map."""
    branches = read_branches(scores, math_scores, allowed)
    values = scores.astype(np.float64, copy=False)
    # Explicit A/B, explicit B/A, independently reversed and restored rows.
    # The last two pairs already have their intended tool in the first row.
    margins = values[:, [3, 4, 5, 7]] - values[:, [4, 3, 6, 8]]
    paired = _choose(margins, allowed[:, None])
    return {
        "native": branches["pred"],
        "contrast": branches["contrast"],
        "rebuild": paired[:, 2:],
        "arithmetic": branches["arithmetic"],
    }, paired[:, :2]


def route(future, choice, paired, branches, explicit):
    """Apply preassigned choices and one- or two-cache allocations to frozen answers."""
    for bits, shape in ((choice, (3, 64)), (paired, (3, 3, 64))):
        if (
            bits.shape != shape
            or bits.dtype.kind not in "biu"
            or not np.isin(bits, [0, 1]).all()
        ):
            raise ValueError("Invalid selected sources or pair allocations")
    if (paired.reshape(3, 3, 8, 8).sum(-1) != 3).any():
        raise ValueError("Expected three two-cache policies in each template")
    choice = choice.astype(np.int64, copy=False)
    policies = np.arange(64)
    native = branches["native"]
    single = native[policies, 1 + choice]
    both = branches["contrast"][policies, choice]
    mixes = np.where(paired[..., None], both[:, None], single[:, None])
    consensus = paired[:, 2, :, None]
    named = np.where(
        consensus, explicit[policies, choice], native[policies, 3 + choice]
    )
    # With two identical blank rows the margin vanishes for both offers.
    blank = np.where(consensus, future.min(-1), native[:, 0])
    direct = future[policies, :, choice]
    controls = np.stack((named, blank, single, both), axis=1)
    return np.concatenate((direct[:, None], mixes, controls), axis=1)


def report():
    future = data.read(8826)["future"]
    allocation = data.read(8827)
    allowed = np.sort(future, axis=-1)
    rows = []
    for n in (8828, 8829):
        raw = data.read(n)
        branches, explicit = decode(raw["scores"], raw["mathScores"], allowed)
        pred = route(
            future, allocation["choice"], allocation["paired"], branches, explicit
        )
        rows.append({"pred": pred, **branches})
    return {
        "run": 8830,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8826, 8830)],
        "methods": METHODS,
        "layout": (
            "Pred by model, error regime (0/25/75%), method, policy and departure. "
            "Native and arithmetic retain all nine branches. Contrast reads copy A-B "
            "and B-A. Rebuild reads reversed then restored pairs in recorded order. "
            "No outcomes or timed predictions enter these decisions."
        ),
    }, {key: np.stack([row[key] for row in rows]) for key in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8830, "policy"), *report())
