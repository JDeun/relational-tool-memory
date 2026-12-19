"""R1624. Sharp in-sample limits for weakening the selected internal output."""

import numpy as np
import rtm_carry_fault_score as trial
import torch

SCORE = "a35c350b600e7040789a3b47463ae2d22c307644c49b24dfcf8949991643c8ea"
b, direct = trial.b, trial.direct
TARGET = 0.0005


def phase_oracle(base, p, y, phase, gate):
    """Fit one scalar per panel, true phase and reader, with known outcomes."""
    result = base.copy()
    d = p - base
    rates = {}
    covered = np.zeros_like(phase)
    for j, name in enumerate(direct.phases.NAMES):
        for route, active in (("temporary", ~gate), ("persistent", gate)):
            mask = (phase == j) & active
            covered += mask
            den = (d * d * mask).sum((1, 2))
            num = ((y - base) * d * mask).sum((1, 2))
            rate = np.clip(
                np.divide(num, den, out=np.zeros_like(den), where=den > 0), 0.0, 1.0
            )
            result += d * mask * rate[:, None, None]
            rates[name + "_" + route] = rate.tolist()
    np.testing.assert_array_equal(covered, np.ones_like(covered))
    return result, rates


def support_floor(base, p, y, allowed):
    assert (
        np.isin(y, [0, 1]).all()
        and min(p.min(), base.min()) >= 0
        and max(p.max(), base.max()) <= 1
    )
    full = (p - y) ** 2
    reduced = (base - y) ** 2
    best = np.where(allowed, np.minimum(full, reduced), full)
    return best.mean((1, 2))


def report():
    prev = trial.reference("1623-fault", SCORE)
    temp, carry, gate, masks = trial.old.load()
    _, base = trial.study.timed.inputs()
    _, _, _, y, phase, _ = direct.load()
    rows = {}
    assert not (gate & masks[1]).any()
    for i, m in enumerate(trial.study.split.MODELS):
        p = trial.study.combine(gate, temp[0, i], carry[0, i])
        panels = [prev[m]["panels"][k] for k in direct.phases.IDS]
        best = np.array(
            [r["brier"] + min(0, min(r["margins"].values())) for r in panels]
        )
        np.testing.assert_allclose(
            ((p - y) ** 2).mean((1, 2)),
            [r["brier"] + r["margins"]["r1619"] for r in panels],
            atol=1e-12,
            rtol=0,
        )
        supports = {
            "none": np.zeros_like(gate),
            "rise": masks[1],
            "temporary": ~gate,
            "persistent": gate,
            "all": np.ones_like(gate),
        }
        floors = {
            name: support_floor(base, p, y, mask) for name, mask in supports.items()
        }
        phase_p, rates = phase_oracle(base, p, y, phase, gate)
        floors["phaseRoute"] = ((phase_p - y) ** 2).mean((1, 2))
        np.testing.assert_allclose(
            floors["all"] + floors["none"],
            floors["temporary"] + floors["persistent"],
            atol=1e-12,
            rtol=0,
        )
        assert np.all(floors["rise"] >= floors["temporary"] - 1e-12)
        assert np.all(
            floors["phaseRoute"]
            <= np.minimum(floors["none"], ((base - y) ** 2).mean((1, 2))) + 1e-12
        )
        assert np.all(floors["phaseRoute"] >= floors["all"] - 1e-12)
        limits = {}
        for name, floor in floors.items():
            gain = best - floor + 1e-12
            limits[name] = {
                "floor": floor.tolist(),
                "upper": gain.tolist(),
                "excluded": int((gain < TARGET).sum()),
            }
        rows[m] = {"best": best.tolist(), "limits": limits, "rates": rates}
    return {
        "run": 1624,
        "controls": SCORE,
        "forecasts": trial.old.LOCK,
        "threshold": TARGET,
        "models": rows,
        "newTargets": 0,
        "heldTargets": y.size,
        "oracleOnly": True,
        "predictionMet": all(
            r["limits"]["rise"]["excluded"] == 3 for r in rows.values()
        )
        and any(r["limits"]["all"]["excluded"] == 0 for r in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
