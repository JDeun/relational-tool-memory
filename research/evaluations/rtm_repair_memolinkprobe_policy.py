"""R8149. Two selective checks for stale reports or a changed transfer rule."""

import numpy as np
import rtm_repair_memointentpair_data as source
from rtm_repair_memoorigin_filter import _calibrate, _posterior
from rtm_repair_memooriginuse_data import env as reports

io, PINS = source.io, source.PINS
REG = "5f997c569f5b2654a2dd600682a1c8b092751a0f"
SEED = 814901
POLICIES = ("adaptive", "greedy", "01", "02", "03", "12", "13", "23", "naive", "none")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memolinkprobe-{label}.json"


DEST = file(8149, "policy")


def env(seed=SEED):
    _, _, flags, errors, bits = reports(seed)
    draw = np.random.default_rng(seed + 1).integers(4, size=8192)
    cause = np.maximum(draw - 1, 0)
    return flags, errors, bits.reshape(-1, 2), cause


def transfer(bits, cause):
    # Deterministic coupling belongs to the simulator, not the inference code.
    normal = bits @ np.array([2, 1])
    reverse = bits @ np.array([1, 2])
    return np.choose(cause, [normal, reverse, 0])


def acquire(d, world, call):
    flags, errors, bits, cause = world
    state = bits @ np.array([2, 1])
    base = 512 + np.arange(len(state)) // 256 * 16
    previous = d["keys"][base]
    current = d["keys"][base + 4 * state]
    changes = current[:, 4::2] ^ current[:, 5::2]
    np.testing.assert_array_equal(changes, bits)
    observed = changes.reshape(1024, 8, 2) ^ errors[..., 8:]
    # The sentinel is attached to service A at commissioning, independent
    # of either user's text. Change only A or only B in a separate fixture.
    archive = np.empty((len(base), 4), np.int64)
    old = previous[:, [4, 6, 0, 0]]
    for i, j in enumerate(base):
        t, pref = str(d["transport"][j]), str(d["preferred"][j])
        for q in range(4):
            if q < 2:
                shift = int(changes[i, q])
            else:
                perturbation = np.array([[1, 0]]) if q == 2 else np.array([[0, 1]])
                shift = int(transfer(perturbation, cause[i : i + 1])[0]) >> 1
            archive[i, q] = call(
                t, "south", pref, 2 + (int(old[i, q]) ^ shift), pref, 7
            )
    return (
        {
            "flag": flags[..., :8].copy(),
            "errors": errors[..., :8].copy(),
            "current": flags[..., 8:].copy(),
            "obs": observed,
        },
        archive,
        old,
    )


def prepare(v):
    _, belief = _calibrate(v["flag"], v["errors"])
    return _posterior(v["current"], v["obs"], belief)[:, :, 0].reshape(-1, 4)


def respond(prob, hidden, infer):
    log = []

    def reveal(step, choice):
        if (
            step != len(log)
            or step >= 2
            or choice.shape != (len(prob), 8)
            or choice.dtype.kind not in "iu"
            or not np.isin(choice, range(4)).all()
        ):
            raise ValueError("Expected a simultaneous round of probes")
        if step and (choice == log[0][0]).any():
            raise ValueError("Repeated probe")
        answer = np.take_along_axis(hidden, choice, axis=1)
        log.append((choice.copy(), answer.copy()))
        return answer

    out = infer(prob.copy(), reveal)
    if len(log) != 2:
        raise ValueError("Expected exactly two probes")
    for k, rows in zip(("probe", "answer"), zip(*log, strict=True), strict=True):
        np.testing.assert_array_equal(out[k], np.stack(rows, axis=-1))
    return out


def report():
    from rtm_repair_memolinkprobe_filter import infer
    from rtm_repair_memoquotaact_cases import accepts

    d = io.load(source.DEST, PINS[8143])
    v, archive, old = acquire(d, env(), accepts)
    prob = prepare(v)
    out = respond(prob, archive ^ old, infer)
    return {
        "run": 8149,
        "registration": REG,
        "sources": [PINS[8143]],
        "seed": SEED,
        "policies": POLICIES,
        "layout": "R436 approvals for two receipt checks and two isolated service changes, 8192 cases. Simulated transfer of changes to a separate sentinel. Only selected responses exposed. Hidden bits and coupling kept outside the posterior calculation. Pre, intermediate and final effective states.",
    }, dict(**v, archive=archive, prob=prob, **out)


if __name__ == "__main__":
    io.save(DEST, *report())
