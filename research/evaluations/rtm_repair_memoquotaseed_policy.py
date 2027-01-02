"""R8074. Freeze three matched initializations under both quantity schedules."""

import re

import numpy as np
import rtm_repair_memoquotaact_policy as prior
import rtm_repair_memoquotabatch_data as source
import rtm_repair_memoquotabatch_policy as batch
import rtm_repair_memoquotaseed_data as p

io, PINS = p.io, p.PINS
DEST = p.file(8074, "policy")
SOURCES = (8063, 8064, 8065, 8071, 8072, 8073)


def _initial(d, raw):
    for seeds in (d["seeds"], raw["seeds"]):
        if seeds.shape != (3,) or seeds.dtype.kind not in "iu" or len(set(seeds)) != 3:
            raise ValueError("Expected three distinct integer seeds")
        np.testing.assert_array_equal(seeds, p.SEEDS)
    initial = raw["initial"]
    if initial.shape != (3, 2, 2, 64) or initial.dtype != np.uint8:
        raise ValueError("Expected initialization hashes by seed, schedule and path")
    digests = set()
    for row in initial:
        digest = row[0, 0].tobytes()
        if not re.fullmatch(rb"[0-9a-f]{64}", digest) or digest in digests:
            raise ValueError("Invalid or repeated initialization digest")
        np.testing.assert_array_equal(row, np.broadcast_to(row[0, 0], row.shape))
        digests.add(digest)


def validate(raw, old, d):
    """Check each schedule against R8071, its mate and the R8063/64 controls."""
    if set(raw) != set(old) | {"seeds", "initial"}:
        raise ValueError("Unexpected seed capture fields")
    _initial(d, raw)
    for name, reference in old.items():
        if (
            raw[name].shape != (3, 2, *reference.shape)
            or raw[name].dtype != reference.dtype
        ):
            raise ValueError(f"Changed layout for {name}")
    random = {**d, "steps": d["randomSteps"]}
    for seed in range(3):
        a, b = ({k: raw[k][seed, j] for k in old} for j in range(2))
        batch.matched(a, b)
        prior.validate(a, random)
        prior.validate(b, d)
        # The grouped schedule shares the original inputs. matched() also
        # enforces their equality with the random arm except for step order.
        for name in (
            "tokens",
            "positions",
            "writePositions",
            "laneIDs",
            "amountIDs",
            "markers",
            "keys",
            "steps",
            "task",
            "layer",
        ):
            np.testing.assert_array_equal(b[name], old[name], err_msg=name)
        for name in ("off", "text"):
            arm = p.ARMS.index(name)
            np.testing.assert_array_equal(
                b["pred"][:, arm], old["pred"][:, arm], err_msg=name
            )
    return {name: raw[name] for name in prior.FIELDS}


def report():
    d = io.load(p.DEST, PINS[8071])
    previous = io.load(source.file(8065, "policy"), PINS[8065])
    rows = []
    for j, model in enumerate(p.MODELS):
        old = io.load(source.file(8063 + j, model), PINS[8063 + j])
        raw = io.load(p.file(8072 + j, model), PINS[8072 + j])
        np.testing.assert_array_equal(old["pred"], previous["pred"][j])
        rows.append(validate(raw, old, d))
    result = {k: np.stack([row[k] for row in rows], axis=2) for k in prior.FIELDS}
    result["direct"] = previous["direct"]
    return {
        "run": 8074,
        "registration": p.REG,
        "sources": [PINS[n] for n in SOURCES],
        "arms": p.ARMS,
        "seeds": p.SEEDS,
        "layout": "R8044 fields by seed, random or grouped schedule, then model. Confirm shared initialization within each pair and path, distinct seeds, and unchanged R8065 inputs and controls. Direct tables retain their original shape.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
