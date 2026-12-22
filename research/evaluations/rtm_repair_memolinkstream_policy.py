"""R8161. Two paired histories. Only previous intervention replies identify drift."""

import numpy as np
import rtm_repair_memolinkexpand_policy as old

source = old.source
io, PINS = old.io, old.PINS
REG = "c1affaf9c5ec5c77fd9b8efdd9b9d07c9cf9a764"
SEED = 816101
POLICIES = ("online", "cumulative", "quarter", "half", "threeQuarters")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memolinkstream-{label}.json"


DEST = file(8161, "policy")


def world(switch, seed=SEED):
    flag, error, bits = old.base.reports(seed)[2:]
    rng = np.random.default_rng(seed + 1)
    high = rng.integers(2, size=8192)
    count = rng.binomial(8, (1 + 6 * high) / 8)
    cutoff = np.tile(np.repeat([1, 2, 3, 1], 64), 32) if switch else np.ones(8192, int)
    flipped = (rng.integers(4, size=8192) < cutoff).astype(np.int64)
    new = rng.integers(8, size=8192) < 1 + 6 * (high ^ flipped)
    code = np.where(
        new, rng.choice([1, 2, 4, 6, 7], size=8192), rng.choice([5, 5, 3, 0], size=8192)
    )
    return (flag, error, bits.reshape(-1, 2), code), count, high, flipped


def audit_choices(prob, count, outcomes, policy):
    log = []

    def reveal(step, choice):
        if (
            step != len(log)
            or step >= 3
            or choice.shape != (len(prob), 5)
            or choice.dtype.kind not in "iu"
            or not np.isin(choice, range(5)).all()
            or any((choice == q).any() for q, _ in log)
        ):
            raise ValueError("Expected three rounds with distinct checks")
        if step < 2 and (choice != step + 2).any():
            raise ValueError("Expected two isolated checks first")
        value = np.take_along_axis(outcomes, choice, axis=1)
        log.append((choice.copy(), value.copy()))
        return value

    out = policy(prob.copy(), count.copy(), reveal)
    if len(log) != 3:
        raise ValueError("Incomplete review")
    for k, rows in zip(("probe", "answer"), zip(*log, strict=True), strict=True):
        np.testing.assert_array_equal(out[k], np.stack(rows, -1))
    return out


def capture(d, switch, call, policy):
    env, count, _, _ = world(switch)
    public, archive, outcomes = old.measure(d, env, call)
    prob = old.base.prepare(public)
    public["currentFlags"] = public.pop("current")
    out = audit_choices(prob, count, outcomes, policy)
    return dict(**public, archive=archive, prob=prob, count=count, **out)


def report():
    from rtm_repair_memolinkstream_filter import infer
    from rtm_repair_memoquotaact_cases import accepts

    d = io.load(source.DEST, PINS[8143])
    cases = [capture(d, s, accepts, infer) for s in (True, False)]
    return {
        "run": 8161,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8143]],
        "policies": POLICIES,
        "layout": "Switching and stable with common randomness. Each of 32 independent streams contains 256 consecutive cases. Pre-observation risk and loss use no current intervention responses to set the prior. Five decisions per case, three observations each.",
    }, {k: np.stack([c[k] for c in cases]) for k in cases[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
