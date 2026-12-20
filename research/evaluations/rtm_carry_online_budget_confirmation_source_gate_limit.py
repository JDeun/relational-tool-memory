"""R5755. A hindsight lower bound for selecting one of three frozen writes."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_gate_score as gate

score = gate.score
DEST = score.path(5755, "gate_limit")
REG = "a2d852dee881d8f5633ee960c68783133d25cb2a"
LOCK = "59a1ea80a42e0b364d94c4d373fd23c799f7d18199bdfea154bd90ea26a389ac"
ARMS = ("zero", "half", "one")
DIRECT = ("recent", "baseline")
MARGIN = 0.001
KEYS = (
    "run",
    "registration",
    "inputDigest",
    "arms",
    "flows",
    "names",
    "seeds",
    "directArms",
    "variants",
    "margin",
)


def evaluate(cost, direct):
    if (
        cost.shape != (len(cost), 2, 3, 3)
        or direct.shape != (len(cost), 2)
        or not len(cost)
    ):
        raise ValueError("Invalid loss dimensions")
    if not np.isfinite(cost).all() or not np.isfinite(direct).all():
        raise ValueError("Nonfinite losses")
    pick = cost.argmin(axis=-1)
    best = cost.min(axis=-1)
    np.testing.assert_array_equal(
        best, np.take_along_axis(cost, pick[..., None], axis=-1)[..., 0]
    )
    floor = best.mean(axis=0)
    forced = cost.mean(axis=0)
    if np.any(floor > forced.min(axis=-1) + 1e-14):
        raise ArithmeticError("Invalid hindsight bound")
    reference = direct.mean(axis=0)
    room = reference.min() - floor
    return {
        "floor": floor,
        "forced": forced,
        "reference": reference,
        "room": room,
        "maskedRoom": forced[..., 0] - floor,
        "excluded": room < MARGIN,
        "counts": np.stack([(pick == i).sum(axis=0) for i in range(3)], axis=-1),
    }, {"choice": pick, "rowMinimum": best}


def report():
    score.source.prev.verify(gate.DEST, LOCK)
    raw = {}
    with np.load(gate.DEST.with_suffix(".npz")) as f:
        arms = tuple(f["arms"])
        assert arms == gate.metrics.ARMS and f["fields"][0] == "loss"
        doc = {
            "run": 5755,
            "registration": REG,
            "inputDigest": LOCK,
            "arms": ARMS,
            "variants": ["original", "adjusted"],
            "directArms": DIRECT,
            "margin": MARGIN,
            **{k: f[k].tolist() for k in ("flows", "names", "seeds")},
        }
        for name, n in zip(doc["flows"], (730, 739), strict=True):
            ids = f[name + "_ids"]
            assert len(ids) == len(np.unique(ids)) == n
            raw[name + "_ids"] = ids
            original = f[name + "_values"][..., 0]
            controls = np.take(original, [arms.index(k) for k in DIRECT], axis=-1)
            direct = controls[:, 0, 0, :]
            np.testing.assert_allclose(
                controls,
                np.broadcast_to(direct[:, None, None, :], controls.shape),
                rtol=0,
                atol=1e-12,
            )
            raw[name + "_direct"] = direct
            doc[name] = {}
            for variant, field in zip(
                doc["variants"], ("values", "adjustedValues"), strict=True
            ):
                costs = np.take(
                    f[name + "_" + field][..., 0],
                    [arms.index(k) for k in ARMS],
                    axis=-1,
                )
                metrics, rows = evaluate(costs, direct)
                prefix = name + "_" + variant + "_"
                raw.update(
                    {
                        prefix + k: a
                        for k, a in {**rows, **metrics, "costs": costs}.items()
                    }
                )
                doc[name][variant] = {
                    **{k: a.tolist() for k, a in metrics.items()},
                    "excludedCount": int(metrics["excluded"].sum()),
                }
        doc["allServiceOriginalExcluded"] = (
            doc["service"]["original"]["excludedCount"] == 6
        )
        doc["axes"] = {
            "floor": "backbone, seed",
            "forced": "backbone, seed, weight",
            "room": "better fixed direct mean minus hindsight floor",
            "maskedRoom": "zero-write mean minus hindsight floor",
        }
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)
