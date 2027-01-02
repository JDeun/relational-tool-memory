"""R7734. Reduce phase changes with the posterior and elapsed rule held fixed."""

import numpy as np
import rtm_repair_memogap_policy as gap
from rtm_repair_memodepend_policy import execute

old = gap.old
io, PINS, src = gap.io, gap.PINS, gap.src
REG = "b8bc781101f4d4704709f4450ed1db6152fe7928"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memosparse-{label}.json"


DEST = file(7734, "policy")
METHODS = (
    "sparse",
    "no discount",
    "hold",
    "odd",
    "even",
    "earlier offset",
    "mirror offset",
    "cause history",
)
RATES = (0.30, 0.35, 0.40, 0.28, 0.33, 0.38)


def schedule():
    t = np.arange(1, 65)
    sparse = np.isin(t % 8, [1, 3, 5, 0])
    table = np.stack(
        [
            sparse,
            sparse,
            sparse,
            t % 2 == 1,
            t % 2 == 0,
            np.isin(t % 4, [2, 3]),
            np.isin(t % 4, [1, 0]),
            sparse,
        ],
        1,
    )
    np.testing.assert_array_equal(table.reshape(32, 2, 8).sum(1), 1)
    return table


def choose(start, truth, rate):
    table = schedule()
    chosen, rev, belief = old.path(start, truth, rate, table[:, :5])
    recent = gap.age(table[:, 0]) == 1
    rev[..., 0] &= recent
    rev[..., 1] &= recent
    all_picks = [chosen]
    all_flips = [rev]
    all_probs = [belief]
    for m in (5, 6):
        sub = table[:, [m, 1, 2, 3, 4]]
        x, y, z = old.path(start, truth, rate, sub)
        all_picks.append(x[..., :1])
        all_flips.append(y[..., :1] & (gap.age(sub[:, 0]) == 1)[:, None])
        all_probs.append(z[..., :1])
    all_picks.append(chosen[..., :1])
    return tuple(np.concatenate(a, -1) for a in (all_picks, all_flips, all_probs))


def simulate():
    rng = np.random.Generator(np.random.PCG64(773401))
    table = schedule()
    cases = []
    for rate in RATES:
        law = old.laws(rate)
        for switch in (64, 32, 25, 39):
            for initial in (0, 1):
                cause = initial ^ (np.arange(64) >= switch)
                start = rng.integers(0, 4, 512)
                u = rng.random((512, 64))
                delta = (u[..., None] >= law[cause].cumsum(1)[None, :, :3]).sum(-1)
                truth = start[:, None] ^ np.bitwise_xor.accumulate(delta, axis=1)
                chosen, rev, belief = choose(start, truth, rate)
                oracle = gap.privileged(cause, table[:, 7])[:, None]
                reverse = np.concatenate(
                    [rev, np.broadcast_to(oracle, (512, 64, 1))], -1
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
    return dict(**d, audit=table, age=gap.age(table[:, 0]), methods=np.array(METHODS))


def report():
    d = io.load(src.DEST, PINS[7719])
    responses = execute(src.factories())
    np.testing.assert_array_equal(responses, d["runs"][:, :, 0])
    if (responses[..., 1] == responses[..., 2]).any():
        raise ValueError("Ambiguous verification")
    return {
        "run": 7734,
        "registration": REG,
        "sources": [PINS[7719]],
        "layout": "Rate, switch position and initial cause flattened. 512 fresh paths per setting. Only the final reference sees causes. Age refers to the offset schedule.",
    }, dict(**simulate(), responses=responses)


if __name__ == "__main__":
    io.save(DEST, *report())
