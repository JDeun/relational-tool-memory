"""R7731. Respect the number of unobserved transitions since the last check."""

import numpy as np
import rtm_repair_memophase_policy as old
from rtm_repair_memodepend_policy import execute

io, PINS, src = old.io, old.PINS, old.src
REG = "a832ed77cfdaa89ba96c36a94bb7228017538335"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memogap-{label}.json"


DEST = file(7731, "policy")
METHODS = (
    "gap aware",
    "ignore gap",
    "no discount",
    "always hold",
    "odd",
    "even",
    "current cause",
    "cause history",
)
INDEX = [0, 0, 1, 2, 3, 4, 0, 0]


def schedule():
    return old.schedule()[:, INDEX]


def age(audit):
    t = np.arange(1, len(audit) + 1)
    return t - np.maximum.accumulate(t * audit)


def privileged(cause, audit):
    # Parity multipliers have equal absolute value for both causes.
    negative = cause == 0
    cumulative = np.cumsum(negative)
    return (cumulative - np.maximum.accumulate(cumulative * audit)) % 2 == 1


def choose(start, truth, rate):
    table = old.schedule()
    chosen, rev, belief = old.path(start, truth, rate, table)
    recent = age(table[:, 0]) == 1
    # No access to unobserved cause labels in these six strategies.
    reverse = rev[..., INDEX[:6]]
    reverse[..., 0] &= recent
    reverse[..., 2] &= recent
    return chosen[..., INDEX], reverse, belief[..., INDEX[:6]]


def simulate():
    rng = np.random.Generator(np.random.PCG64(773101))
    table = schedule()
    cases = []
    for rate in (0.30, 0.35, 0.40):
        law = old.laws(rate)
        for switch in (64, 32, 25, 39):
            for initial in (0, 1):
                cause = initial ^ (np.arange(64) >= switch)
                start = rng.integers(0, 4, 512)
                u = rng.random((512, 64))
                delta = (u[..., None] >= law[cause].cumsum(1)[None, :, :3]).sum(-1)
                truth = start[:, None] ^ np.bitwise_xor.accumulate(delta, axis=1)
                chosen, rev, belief = choose(start, truth, rate)
                oracle = np.column_stack(
                    ((cause == 0) & ~table[:, 6], privileged(cause, table[:, 7]))
                )
                reverse = np.concatenate(
                    [rev, np.broadcast_to(oracle, (512, 64, 2))], -1
                )
                cases.append(
                    (
                        rate,
                        switch,
                        cause,
                        old.BITS[start],
                        old.BITS[truth],
                        old.BITS[chosen],
                        reverse,
                        belief,
                    )
                )
    d = dict(
        zip(
            ("rate", "switch", "cause", "start", "truth", "pick", "reverse", "belief"),
            map(np.stack, zip(*cases, strict=True)),
            strict=True,
        )
    )
    return dict(**d, audit=table, age=age(table[:, 0]), methods=np.array(METHODS))


def report():
    d = io.load(src.DEST, PINS[7719])
    responses = execute(src.factories())
    np.testing.assert_array_equal(responses, d["runs"][:, :, 0])
    if (responses[..., 1] == responses[..., 2]).any():
        raise ValueError("Ambiguous verification")
    return {
        "run": 7731,
        "registration": REG,
        "sources": [PINS[7719]],
        "layout": "Rate, switch position and initial cause flattened. 512 fresh paths per setting. The two final reference methods alone observe true causes. Age refers to the offset schedule.",
    }, dict(**simulate(), responses=responses)


if __name__ == "__main__":
    io.save(DEST, *report())
