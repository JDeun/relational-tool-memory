"""R4653. Descriptive training-only exposure of the verified cause estimates."""

import json

import numpy as np
import rtm_carry_online_budget_verified_state as state


def report():
    rows = {}
    for i, n in enumerate(state.past.RUNS):
        with np.load(state.path(i)) as src:
            assert int(src["trial"]) == n
            a, b = src["state"][:, :, :, 0]
            steps = src["steps"]
            flips = src["flips"]
        source = state.past.archive.PATHS[n]
        assert state.model.sha(source) == state.past.receipt.LOCKS[i]
        with np.load(source) as f:
            error = f["grid"][..., 5, 0]
        w = state.factor.seal.allocation(error)
        np.testing.assert_allclose(w.sum((1, 2)), 128, atol=1e-12, rtol=0)

        def direction(x):
            return x[..., 2] - x[..., 0]

        reverse = (direction(a) > 0) != (direction(b) > 0)
        strict = (
            (direction(a) * direction(b) < 0)
            & (abs(direction(a)) > 1e-12)
            & (abs(direction(b)) > 1e-12)
        )
        assert not (strict & ~reverse).any()
        corrected = np.broadcast_to((flips & 32) > 0, w.shape)
        data = {}
        for key, mask in (
            ("all", np.ones_like(reverse)),
            ("corrected", corrected),
            ("matched", ~corrected),
        ):
            data[key] = {
                "paths": int(mask.sum()),
                "reversed": int((reverse & mask).sum()),
                "strict": int((strict & mask).sum()),
                "budget": float(w[mask].sum()),
                "reverseMass": float(w[mask & reverse].sum()),
                "strictMass": float(w[mask & strict].sum()),
                "movements": np.average(
                    abs(b - a)[mask], weights=w[mask], axis=0
                ).tolist(),
            }
        rows[n] = {
            "source": state.model.sha(state.path(i)),
            "late": int((steps[:, 6] > steps[:, 5] + 2).sum()),
            "rows": data,
        }
    totals = {
        k: {
            col: sum(d["rows"][k][col] for d in rows.values())
            for col in (
                "paths",
                "reversed",
                "strict",
                "budget",
                "reverseMass",
                "strictMass",
            )
        }
        for k in ("all", "matched", "corrected")
    }
    for k, v in totals["all"].items():
        assert abs(v - totals["matched"][k] - totals["corrected"][k]) < 1e-10
    return {"run": 4653, "trials": rows, "totals": totals}


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
