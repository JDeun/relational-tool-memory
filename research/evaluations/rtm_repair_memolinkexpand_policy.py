"""R8152. Joint interventions can expose effects outside the original three rules."""

from itertools import combinations

import numpy as np
import rtm_repair_memolinkprobe_policy as base

source = base.source
io, PINS = base.io, base.PINS
REG = "e31b7a0ec3b11afad33387fa6eb7ad551ad0b1de"
SEED = 815201
POLICIES = (
    "joint",
    "current",
    "uniform",
    "recover",
    *("".join(map(str, t)) for t in combinations(range(5), 3)),
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memolinkexpand-{label}.json"


DEST = file(8152, "policy")


def world(seed=SEED):
    flag, error, bits = base.reports(seed)[2:]
    rng = np.random.default_rng(seed + 1)
    new = rng.integers(2, size=8192)
    legacy = rng.choice([5, 5, 3, 0], size=8192)
    other = rng.choice([1, 2, 4, 6, 7], size=8192)
    return flag, error, bits.reshape(-1, 2), np.where(new, other, legacy)


def future(seed=SEED):
    return np.random.default_rng(seed + 2).integers(1, 4, size=8192)


def measure(data, env, call):
    flags, errors, bits, code = env
    rows = 512 + 16 * (np.arange(len(code)) // 256)
    keys = data["keys"]
    old = keys[rows][:, [4, 6, 0, 0, 0]]
    active = keys[rows + 4 * (bits @ np.array([2, 1]))]
    effective = active[:, 4::2] ^ active[:, 5::2]
    np.testing.assert_array_equal(effective, bits)
    v = {
        "flag": flags[:, :, :8].copy(),
        "errors": errors[:, :, :8].copy(),
        "current": flags[:, :, 8:].copy(),
        "obs": effective.reshape(errors.shape[:2] + (2,)) ^ errors[:, :, 8:],
    }
    archive = np.empty_like(old)
    for i, j in enumerate(rows):
        transport = str(data["transport"][j])
        lane = str(data["preferred"][j])
        for q in range(5):
            # Sentinel probes set A only, B only, then both.
            shift = effective[i, q] if q < 2 else (code[i] >> (4 - q)) & 1
            archive[i, q] = call(
                transport, "south", lane, 2 + int(old[i, q] ^ shift), lane, 7
            )
    return v, archive, archive ^ old


def respond(prob, outcomes, infer):
    log = []

    def reveal(step, choice):
        if (
            step != len(log)
            or step >= 3
            or choice.shape != (len(prob), 14)
            or choice.dtype.kind not in "iu"
            or not np.isin(choice, range(5)).all()
            or any((choice == q).any() for q, _ in log)
        ):
            raise ValueError("Expected three distinct checks per method")
        result = np.take_along_axis(outcomes, choice, axis=1)
        log.append((choice.copy(), result.copy()))
        return result

    out = infer(prob.copy(), reveal)
    if len(log) != 3:
        raise ValueError("Expected three rounds")
    for k, rows in zip(("probe", "answer"), zip(*log, strict=True), strict=True):
        np.testing.assert_array_equal(out[k], np.stack(rows, -1))
    return out


def report():
    from rtm_repair_memolinkexpand_filter import infer
    from rtm_repair_memoquotaact_cases import accepts

    d = io.load(source.DEST, PINS[8143])
    public, archive, answers = measure(d, world(), accepts)
    prob = base.prepare(public)
    public["currentFlags"] = public.pop("current")
    out = respond(prob, answers, infer)
    return {
        "run": 8152,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8143]],
        "policies": POLICIES,
        "layout": "Current MAP and three future contingencies frozen separately. No access to future states during acquisition. Each method sees only its three selected replies out of five logged potential R436 receipts.",
    }, dict(**public, archive=archive, prob=prob, **out)


if __name__ == "__main__":
    io.save(DEST, *report())
