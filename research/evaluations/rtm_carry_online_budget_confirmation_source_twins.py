"""R5640. Identical count histories can imply opposite current classes."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_consistency as source

prev = source.prev
check, shift = prev.check, prev.shift
REG = "54a84ea926f8174be2e3d833d8f2694678317a59"
LOCK = "79bf63d10910ef4b6189cae57a72d8576af37cc2d905f5234c3427e0a9d29877"
DEST = check.ROOT / "rtm-autoresearch-5640-confirmation-source-twins.json"
RAW = DEST.with_suffix(".npz")
PATHS = (((36,), (40,), (44,)), ((34, 46), (36, 44), (38, 42)))
LAWS = ("A", "B", "equal")
GATES = ("improved", "unique")
METHODS = ("consistency", "full", "ignore")


def bounds(q, cost):
    p = np.mean(q)
    gain = (0.25 * (q[1] - q[0])) ** 2 / (p * (1 - p))
    return np.array([0.25, 0.25 - min(0.25, max(0, gain - cost))])


def laws(grid, q):
    a, b = (
        shift.unseen.distribution(grid, q, paths, np.full(3, 1 / 3)) for paths in PATHS
    )
    np.testing.assert_allclose(a, b[..., ::-1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(a.sum((1, 2)), b.sum((1, 2)), atol=1e-12, rtol=0)
    return a, b


def qualify(panel):
    if panel.shape != (3, 3, 64, 3, 8, 3):
        raise ValueError("Expected seed law repeat method arm field")
    test = panel[:, :2]
    hidden = test[:, :, :, 0, 0, :2]
    better = (hidden[..., None, :] < test[:, :, :, 1:, 0, :2]).all((1, 3, 4))
    idx = [shift.ARMS.index(k) for k in prev.old.CONTROLS]
    wins = (hidden[..., None, :] < np.take(test[:, :, :, 0, :, :2], idx, axis=3)).all(
        (1, 3, 4)
    )
    return np.stack([better, better & wins], axis=-1)


def evaluate(joints, data, v, strength, lower):
    panels = []
    residual = 0.0
    for i, w in enumerate(strength):
        fitted, p = prev.forecasts(data, v, i)
        coeff = np.column_stack([w, np.ones_like(w), np.zeros_like(w)])
        factors = np.broadcast_to(coeff[..., None], (*coeff.shape, 8))
        scores = prev.evaluate(joints, p, fitted, data, factors)
        mix = scores.mean(0)
        # For a uniform label independent of x, squared loss is .25 + (p-.5)^2.
        excess = ((p - 0.5) ** 2) @ joints[0].sum((1, 2))
        exact = 0.25 + factors**2 * excess
        np.testing.assert_allclose(mix[..., 0], exact, atol=1e-12, rtol=0)
        residual = max(residual, float(np.max(np.abs(mix[..., 0] - exact))))
        if (mix[..., :2] < lower - 1e-12).any():
            raise ValueError("Impossible pooled performance")
        panels.append(np.concatenate([scores, mix[None]], axis=0))
    panel = np.stack(panels)
    flags = qualify(panel)
    counts = flags.sum(1)
    doc = {
        "counts": counts.tolist(),
        "improved": bool((counts[:, 0] >= 60).all()),
        "pass": bool((counts[:, 1] >= 60).all()),
        "mean": panel.mean((0, 2)).tolist(),
        "maxResidual": residual,
    }
    return doc, panel, flags


def report():
    prev.verify(source.DEST, LOCK)
    src, data = check.load(0)
    joints = laws(data["grid"], data["q"])
    lower = bounds(data["q"], float(data["cost"]))
    draws = np.stack(
        [
            np.random.default_rng(np.random.SeedSequence([5640, r])).multinomial(
                131072, joints[0].sum((1, 2))
            )
            for r in range(64)
        ]
    )
    est = np.stack(
        [
            source.coherence.estimate(
                draws, data["grid"][:, 2], check.policy.controls(data, i)[0]
            )
            for i in range(3)
        ]
    )
    raw = {"draws": draws, "estimates": est, "joints": np.stack(joints)}
    doc = {
        "run": 5640,
        "registration": REG,
        "source": LOCK,
        "laws": LAWS,
        "paths": PATHS,
        "methods": METHODS,
        "arms": shift.ARMS,
        "controls": prev.old.CONTROLS,
        "gates": GATES,
        "fields": prev.score.FIELDS,
        "fit": source.coherence.FIELDS,
        "checkCost": float(data["cost"]),
        "lowerBounds": lower.tolist(),
        "pooledOracle": prev.score.evaluate(
            sum(joints) / 2,
            np.full(4913, 0.5),
            data["q"],
            data["q"],
            float(data["cost"]),
            1.0,
        ).tolist(),
        "maxProbabilityError": float(np.abs(joints[0] - joints[1][..., ::-1]).max()),
        "meanStrength": est[..., 2].mean(1).tolist(),
        "axes": {
            "draws": "repeat gridRow",
            "joints": "lawAB gridRow path currentClass",
            "estimates": "seed repeat fit",
            "panel": "seed law repeat method arm field",
            "flags": "seed repeat gate",
            "counts": "seed gate",
            "mean": "law method arm field",
        },
    }
    np.testing.assert_allclose(doc["pooledOracle"][:2], lower, atol=1e-12, rtol=0)
    for j, name in enumerate(check.MODELS):
        meta, v = shift.comparison.read(j)
        check.audit(meta, src["raw"], v)
        doc[name], raw[name + "_panel"], raw[name + "_flags"] = evaluate(
            joints, data, v, est[..., 2], lower
        )
    for key in ("improved", "pass"):
        doc[key] = all(doc[n][key] for n in check.MODELS)
    return doc, raw


def save(doc, raw):
    prev.old.check_arrays(
        RAW,
        {
            **{
                k: doc[k]
                for k in (
                    "run",
                    "registration",
                    "arms",
                    "laws",
                    "methods",
                    "fields",
                    "gates",
                    "fit",
                )
            },
            **raw,
        },
    )
    doc["raw"] = check.sha(RAW)
    buf = json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(buf)
    if DEST.read_text() != buf:
        raise ValueError("Different replay")
    print(check.sha(DEST))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    save(*report())
