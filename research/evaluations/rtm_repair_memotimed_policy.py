"""R8128. Ask for an original at a selected time, before taking the action."""

import numpy as np
import rtm_repair_memodrifttrust_policy as old

source = old.source
io, PINS = source.io, source.PINS
REG = "e28ca152e722a0bce27ffdb0168ecc9f12dab71a"
SEED = 812801
POLICIES = ("adaptive", "first", "second", "third", "badFlag", "none")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotimed-{label}.json"


DEST = file(8128, "policy")


def apply(public, exact, policy):
    log = np.full((2, 128, 24, 6), -1, np.int64)
    ticks = []

    def reveal(t, mask):
        if (
            t != len(ticks)
            or not 0 <= t < 24
            or mask.shape != (2, 128, 6)
            or mask.dtype != bool
        ):
            raise ValueError("Expected one simultaneous request per tick")
        ticks.append(t)
        log[:, :, t] = np.where(mask, exact[:, :, t, None], -1)
        return log[:, :, t].copy()

    out = policy(*(public[k].copy() for k in ("initial", "obs", "flag")), reveal)
    if len(ticks) != 24:
        raise ValueError("Incomplete history")
    np.testing.assert_array_equal(out["review"], log)
    used = log >= 0
    np.testing.assert_array_equal(used[..., :5].reshape(2, 128, 4, 6, 5).sum(3), 1)
    if (
        used[..., 5].any()
        or used[:, :, np.arange(24) % 2 != (np.arange(24) // 6) % 2].any()
    ):
        raise ValueError("Unexpected review")
    return out


def report():
    from rtm_repair_memoquotaact_cases import accepts
    from rtm_repair_memotimed_filter import infer

    d = io.load(source.DEST, PINS[8104])
    env = old.generate(SEED)
    raw, archive = old.acquire(d, env, accepts)
    # Discard R8116's fixed schedule, back out change bits from actual approvals.
    public = {k: raw[k] for k in ("initial", "obs", "flag")}
    past = d["keys"][256::16, 4::2].repeat(4, axis=0)[:, np.arange(24) % 2]
    out = apply(public, archive ^ past, infer)
    return {
        "run": 8128,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8104]],
        "policies": POLICIES,
        "layout": "Two panels of 128 streams, 24 ticks, six policies. One exact review per six ticks on alternating services except no review. Decisions are made after selected disclosures. A shadow omits just the current review until the next report for that service.",
    }, dict(**public, archive=archive, **out)


if __name__ == "__main__":
    io.save(DEST, *report())
