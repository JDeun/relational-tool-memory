"""R1816. Label-free ceiling under shared shrinkage of the two forecasts."""

import json

import numpy as np
import rtm_trust_receipt_preserve as study

LOCK = "3fbfb29b76898a120522ac720fdffcc6f03c3628b98488892b1a8534451ca4a4"
NAMES = study.trial.NAMES
CONTROLS = ("permuted", "direct", "nonlinear", "same_mixed", "constant", "off")


def envelope(base, internal, other, e):
    assert base.shape == internal.shape == other.shape and base.shape[0] == 2

    def average(x):
        return (1 - e) * x[0] + e * x[1]

    fixed = []
    scaled = []
    quad = average((other - base) ** 2 - (internal - base) ** 2)
    for y in (0, 1):
        linear = average(2 * (base - y) * (other - internal))
        endpoint = average((other - y) ** 2 - (internal - y) ** 2)
        np.testing.assert_allclose(linear + quad, endpoint, atol=1e-12, rtol=0)
        vertex = np.divide(
            -linear, 2 * quad, out=np.zeros_like(quad), where=quad < 0
        ).clip(0, 1)
        fixed.append(endpoint)
        scaled.append(
            np.maximum.reduce(
                [np.zeros_like(quad), endpoint, vertex * (linear + vertex * quad)]
            )
        )
    return np.maximum(*fixed), np.maximum(*scaled)


def report():
    assert study.data.seal.sha(study.PATH) == LOCK
    assert study.data.seal.sha(study.data.PATH) == study.head.LOCK
    items = study.frozen.inputs()[0]["entries"]
    masks = {"fresh": np.array([it["matched"] for it in items], bool).ravel()}
    with np.load(study.data.PATH, allow_pickle=False) as src:
        masks.update({key: src[key + "Matched"] for key in ("old", "new")})
    out = {}
    with np.load(study.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == NAMES
        for key, mask in masks.items():
            pred = f[key]
            for name, start in (("usual", 0), ("shifted", 128)):
                idx = np.flatnonzero(mask[start : start + 128]) + start
                assert len(idx) == 64
                panel = {}
                for e, p in zip(study.trial.tool.RATES, pred, strict=True):

                    def select(k, values=p, indices=idx):
                        return values[NAMES.index(k)][:, indices]

                    controls = {}
                    for k in CONTROLS:
                        fixed, scaled = envelope(
                            select("off"), select("internal"), select(k), e
                        )
                        controls[k] = {
                            "fixed": float(fixed.mean()),
                            "scaled": float(scaled.mean()),
                            "infeasible": bool(scaled.mean() + 1e-10 < 0.0005),
                        }
                    panel[str(e)] = controls
                out[key + "_" + name] = panel
    return {
        "run": 1816,
        "source": LOCK,
        "newTargets": 0,
        "panels": out,
        "belowAtTen": sum(v["0.1"]["permuted"]["infeasible"] for v in out.values()),
    }


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, sort_keys=True, indent=2))
