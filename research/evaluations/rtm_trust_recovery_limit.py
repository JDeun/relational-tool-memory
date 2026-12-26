"""R1334. A hindsight bound for two recovery scores at fixed readout endpoints."""

import numpy as np
import rtm_monotone_limit as iso
import rtm_trust_recovery_score as stage
import torch

r, b = stage.r, stage.b


def bounds(y, base, corrected, scores, best):
    delta = corrected - base
    t = y - base
    off = float(np.mean(t * t))

    def emit(w, gap):
        loss = float(((t - delta * w) ** 2).mean())
        assert loss <= off + 1e-12
        slack = gap + 1e-12
        return {
            "loss": loss,
            "gap": gap,
            "levels": len(np.unique(w)),
            "vsOffUpper": off - loss + slack,
            "vsBestUpper": best - loss + slack,
            "below": bool(best - loss + slack < 0.0005),
        }

    # Binary observations put a minimum of this quadratic at an endpoint.
    assert (
        np.isin(y, [0, 1]).all()
        and min(base.min(), corrected.min()) >= 0
        and max(base.max(), corrected.max()) <= 1
    )
    independent = emit((delta * t > 0).astype(float), 0.0)
    np.testing.assert_allclose(
        independent["loss"],
        np.minimum(t * t, (t - delta) ** 2).mean(),
        atol=1e-12,
        rtol=0,
    )
    out = {"free": independent}
    for k, a in scores.items():
        w, slack = iso.solve(a, delta, t)
        row = emit(w, slack)
        assert independent["loss"] <= row["loss"] + 1e-12
        assert row["loss"] <= np.mean((t - delta * a) ** 2) + 1e-12
        out[k] = row
    return out


def report():
    iso.check()
    locked, prior, doc, inputs, values = stage.load()
    z, _ = r.p.inputs()
    weights = {k: r.p.direct.split(g) for k, g in r.gates(z).items() if k != "cut"}
    panels = {}
    for name, (raw, y, _) in inputs.items():
        controls = raw | values[name]
        loss = {k: float(((v - y) ** 2).mean()) for k, v in controls.items()}
        best = min(loss, key=loss.get)
        base = np.array(doc["base"]["tool"][name])
        np.testing.assert_allclose(base, controls["age_both"], rtol=0, atol=1e-12)
        rows = {}
        for m, record in prior["models"].items():
            pred = np.asarray(record["outputs"]["fault"]["tool"][name])
            gates = {}
            for k, a in weights.items():
                replay = np.asarray(locked["models"][m]["outputs"][k]["tool"][name])
                np.testing.assert_allclose(
                    base + a[name] * (pred - base), replay, atol=1e-12, rtol=0
                )
                gates[k] = a[name].ravel()
            rows[m] = bounds(y.ravel(), base.ravel(), pred.ravel(), gates, loss[best])
        panels[name] = {
            "best": best,
            "brier": loss[best],
            "nDirect": len(loss),
            "models": rows,
        }
    return {
        "run": 1334,
        "source": stage.LOCK,
        "newTargets": 0,
        "heldTargets": 12288,
        "eligible": False,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
