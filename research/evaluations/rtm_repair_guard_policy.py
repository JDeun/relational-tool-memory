"""R6647. Lock both roles and the new residual readers without exposing a key."""

import json

import numpy as np
import rtm_repair_guard_data as data
import rtm_repair_span_policy as prior

io = data.io
PINS = data.PINS
DEST = data.file(6647, "policy")
HEADS = (*prior.HEADS, "guard", "guardLinear", "guardTanh", "noInteraction")
GATES = (0, 6, 7)
MAIN = 35
DIRECT = (*range(2, 31), 36, 37)
FIXED = tuple(range(31, 35))


def report():
    before = io.load(prior.DEST, PINS[6627])["choice"]
    if (
        before.shape != (2, 2, 2, 35, *prior.SHAPE)
        or prior.EXT != slice(2, 31)
        or prior.MATCH != slice(31, 35)
    ):
        raise ValueError("Unexpected fixed readers")
    z = io.load(prior.replica.trust.DEST, PINS[6591])
    new = np.empty((*before.shape[:3], 4, *prior.SHAPE), dtype=np.int8)
    null = np.empty((2, 2, 2, 48), dtype=np.int8)
    for j, name in enumerate(data.MODELS):
        path = data.file(6645 + j, "apply-" + name)
        u = io.load(path, PINS[6645 + j])
        meta = json.loads(path.read_text())
        old = io.load(data.span.file(6625 + j, "apply-" + name), PINS[6625 + j])
        trace = {
            k: z[k][j] if k in ("gate", "weight") else z[k]
            for k in ("gate", "weight", "ticket", "observed")
        }
        if (
            meta["traceDigest"] != prior.replica.trace_digest(trace)
            or meta["conditions"] != list(prior.CONDITIONS)
            or meta["registration"] != data.REG
        ):
            raise ValueError("Evidence mismatch")
        for r, role in enumerate(prior.ROLES):
            p = role + "_"
            np.testing.assert_array_equal(u[p + "base"], old[p + "base"])
            for key in ("margin", "external", "zero", "null"):
                if not np.isfinite(u[p + key]).all():
                    raise ValueError("Non-finite output")
            arr = np.concatenate(
                [u[p + "margin"][:, None], u[p + "external"], u[p + "zero"][:, None]], 1
            )
            new[j, :, r] = np.sign(arr)
            null[j, :, r] = np.sign(u[p + "null"])
    return {
        "run": 6647,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6591, 6625, 6626, 6627, 6645, 6646)],
        "heads": HEADS,
        "roles": prior.ROLES,
        "conditions": prior.CONDITIONS,
        "layout": "Forced signs by model, seed, role, reader, condition, population, path and time. Frozen R6627 followed by conditional internal, residual linear, residual tanh, then first half only. Null retains the signed intent and base with histories zeroed and is indexed by ticket.",
    }, {"choice": np.concatenate([before, new], axis=3), "null": null}


if __name__ == "__main__":
    io.save(DEST, *report())
