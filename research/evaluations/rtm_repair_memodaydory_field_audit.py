"""Examine a sealed training-only interaction before authorizing any new forward pass."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_field_run as run
from rtm_repair_memodaydory_field_bound import envelope


def enumerate_fields(unary, coupling):
    """Marginal half-log-odds by summing each of four sign assignments."""
    left, right = unary[:, ::2], unary[:, 1::2]

    def half(u, v):
        masses = [
            sum(np.exp(i * u + j * v + (i * j) * coupling) for j in (-1, 1))
            for i in (-1, 1)
        ]
        return np.log(masses[1] / masses[0]) * 0.5

    return np.stack([half(left, right), half(right, left)], axis=2).reshape(unary.shape)


def metrics(z, y, rows):
    if not np.array_equal(z["rows"], rows) or any(
        not np.isfinite(v).all() for v in z.values()
    ):
        raise ValueError("Corrupted layout or nonfinite outputs")
    chosen = z["effective"]
    pending = abs(z["later"]) < run.C
    default = np.where(pending, z["base"], z["later"]) > 0
    direct = {"base": z["base"] > 0, "late": default}
    for k in ("unary", "joint", "scalar", "virtual"):
        direct[k] = np.where(chosen, z[k] > 0, default)
    limit = envelope(y, chosen, default, direct, rows, pending)
    weak = abs(z["level"]) < run.C
    if (
        np.any(chosen & ~weak)
        or np.any(abs(z["amplitude"]) > z["cap"])
        or not np.array_equal(chosen, z["amplitude"] != 0)
    ):
        raise ArithmeticError("Invalid eligibility")
    dual = weak.reshape(8, 4, 2).all(2).repeat(2, axis=1)

    def match(k, p):
        return z[k].tobytes() == z[p].tobytes()

    err = {
        "level": float(abs(z["before"] - z["level"]).max()),
        "message": float(
            abs(z["joint"] - enumerate_fields(z["unary"], z["coupling"])).max()
        ),
        "score": float(abs(z["score"] - z["scalar"]).max()),
        "virtual": float(abs(z["explicitVirtual"] - z["virtual"]).max()),
    }
    consistency = {
        "deletion": match("erased", "before"),
        "reapplication": match("reapplied", "score"),
        "sign": np.array_equal(z["score"] > 0, z["scalar"] > 0),
        "cut": np.array_equal(abs(z["score"]) >= run.C, abs(z["scalar"]) >= run.C),
        "virtualSign": np.array_equal(z["virtual"] > 0, z["explicitVirtual"] > 0),
        "tolerance": max(err.values()) <= 1e-9,
    }
    delta = z["amplitude"][:, :, None] * z["v"][:, None, :]
    if not np.array_equal(delta, z["delta"]) or not np.array_equal(
        z["source"] + delta, z["post"]
    ):
        raise ArithmeticError("Unexpected state update")
    complete = (chosen & dual).reshape(8, 4, 2).all(2)
    resource = all(limit["maxDropsByBatch"][j] > 0 for j in (1, 2))

    def hits(mask):
        return {
            k: int(((z[k] > 0) == y)[mask].sum())
            for k in (
                "level",
                "trend",
                "unary",
                "joint",
                "score",
                "reverse",
                "erased",
                "reapplied",
                "scalar",
                "virtual",
                "later",
                "base",
            )
        }

    return {
        "bound": limit,
        "weakPairs": int(dual.sum() // 2),
        "bothChanged": int(complete.sum()),
        "consistency": consistency,
        "maxErrors": err,
        "bothWeakHits": hits(dual),
        "hits": hits(np.ones_like(y)),
        "chosenHits": hits(chosen),
        "maxDisplacement": float(np.linalg.norm(delta, axis=2).max()),
        "resourceOpportunity": resource,
        "advance": bool(
            all(consistency.values())
            and limit["possible"]
            and resource
            and complete.any()
        ),
    }


def audit(folder, seal):
    from rtm_repair_memodaydory_slope_prepare import design, targets

    z = run.verify(folder, seal)
    rows = run.row_order(design(984101)[1])
    truth = targets(984101)[0].ravel()[rows]
    return {
        "seal": seal,
        "trainingOnly": True,
        "plans": {k: metrics(v, truth, rows) for k, v in z.items()},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), sys.argv[2]), allow_nan=False, sort_keys=True
        )
    )
