"""R8155. Reserve two falsification checks before choosing the final observation."""

import numpy as np
import rtm_repair_memolinkexpand_policy as old

source = old.source
io, PINS = old.io, old.PINS
REG = "4cca0ce41c06eaf347a99e28cdbdf5d92f7df822"
SEED = 815501
POLICIES = (
    "adapt",
    "stable",
    "half",
    "quarter",
    "flat",
    "restart",
    "full",
    *old.POLICIES,
)
FIELDS = ("probe", "answer", "current", "future", "novel", "posterior")


def file(n, label):
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memolinkchallenge-{label}.json"
    )


DEST = file(8155, "policy")


def world(seed=SEED):
    flag, error, bits = old.base.reports(seed)[2:]
    rng = np.random.default_rng(seed + 1)
    high = rng.integers(2, size=8192)
    count = rng.binomial(8, (1 + 6 * high) / 8)
    flipped = (rng.integers(4, size=8192) == 0).astype(np.int64)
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
            or choice.shape != (len(prob), 7)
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


def report():
    from rtm_repair_memolinkchallenge_filter import infer
    from rtm_repair_memolinkexpand_filter import infer as reference
    from rtm_repair_memoquotaact_cases import accepts

    d = io.load(source.DEST, PINS[8143])
    env, count, _, _ = world()
    public, archive, outcomes = old.measure(d, env, accepts)
    prob = old.base.prepare(public)
    public["currentFlags"] = public.pop("current")
    proposed = audit_choices(prob, count, outcomes, infer)
    original = old.respond(prob, outcomes, reference)
    out = {k: np.concatenate((proposed[k], original[k]), axis=1) for k in FIELDS}
    return {
        "run": 8155,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8143]],
        "policies": POLICIES,
        "layout": "Seven policies reserve two isolated interventions and fourteen controls use R8152. Every arm receives three answers. Historical exception counts only, no latent rate or inversion flag. Future choices precede disclosure.",
    }, dict(
        **public,
        archive=archive,
        prob=prob,
        prior=proposed["prior"],
        count=count,
        **out,
    )


if __name__ == "__main__":
    io.save(DEST, *report())
