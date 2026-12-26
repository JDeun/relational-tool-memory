"""R5627. Infer current risk and a possible change point from three segments."""

import json
from itertools import product
from math import comb

import numpy as np
import rtm_carry_online_budget_confirmation_source_hazard as ref

REG = "744da33dd910e0ac018c58efedb9c0c219fd8cc3"
LOCK = "111a9801f744441ef0e4ed50ae4046ed7d57d6625edf256d3d3539ed9dab689f"
SRC = ref.DEST.with_name("rtm-autoresearch-5624-confirmation-source-hazard-fit.json")
DEST = ref.DEST.with_name("rtm-autoresearch-5627-confirmation-source-changepoint.json")
RAW = DEST.with_suffix(".npz")
TIMING = np.array([0.5, 0.25, 0.25])
# Index 0 means no change. Before a change the type is opposite the current one.
HIGH = np.array(
    [[[int((j < b) ^ bool(c)) for j in range(3)] for c in (0, 1)] for b in range(3)]
)
MODELS = ref.shift.MODELS
ARMS = ref.shift.ARMS
FIELDS = ("current", "timing", "all", "recent", "prior", "modeAccuracy")
GATES = ("improved", "beatsCounts", "pass")


def population():
    grid = np.array(list(product(range(17), repeat=3)))
    pmf = np.array(
        [
            [comb(16, t) * q**t * (1 - q) ** (16 - t) for t in range(17)]
            for q in map(ref.probability, ref.RISKS)
        ]
    )
    probabilities = pmf[HIGH[None], grid[:, None, None, :]]
    joint = probabilities.prod(axis=-1) * TIMING[None, :, None] / 2
    np.testing.assert_allclose(
        joint.sum(0), np.repeat(TIMING[:, None] / 2, 2, axis=1), rtol=0, atol=1e-13
    )
    return grid, joint


def posterior(z):
    z = np.asarray(z, float)
    if z.shape[-1:] != (3,) or not np.isfinite(z).all():
        raise ValueError("Expected finite segment log likelihood ratios")
    evidence = z @ HIGH.reshape(6, 3).T
    evidence = evidence.reshape(*z.shape[:-1], 3, 2) + np.log(TIMING)[:, None]
    w = np.exp(evidence - evidence.max(axis=(-2, -1), keepdims=True))
    return w / w.sum(axis=(-2, -1), keepdims=True)


def segment(terms, grid):
    return terms[..., 0, None, None] * grid + terms[..., 1, None, None] * (16 - grid)


def oracle():
    a, b = map(ref.probability, ref.RISKS)
    return np.log([b / a, (1 - b) / (1 - a)])


def score(z, post, joint):
    """Score heads separately before averaging, including true timing strata."""
    p = post[..., 1].sum(-1)
    when = post.sum(-1)
    full = 0.5 + 0.5 * np.tanh(z.sum(-1) * 0.5)
    recent = 0.5 + 0.5 * np.tanh(z[..., 2] * 0.5)
    timing_sq = (when**2).sum(-1)
    selected = when.argmax(-1)
    results = []
    for t, prior in enumerate(TIMING):
        lo, hi = joint[:, t].T / prior
        mass = lo + hi

        def loss(v, lo=lo, hi=hi):
            return (v**2) @ lo + ((1 - v) ** 2) @ hi

        results.append(
            np.stack(
                (
                    loss(p),
                    (1 + timing_sq - 2 * when[..., t]) @ mass,
                    loss(full),
                    loss(recent),
                    np.full(len(p), 1 + TIMING @ TIMING - 2 * prior),
                    (selected == t) @ mass,
                ),
                axis=1,
            )
        )
    return np.stack(results, axis=1)


def inspect(terms, grid, joint):
    z = segment(terms, grid)
    pred = posterior(z)
    values = score(z, pred, joint)
    symmetric = float(abs(pred - posterior(-z)[..., ::-1]).max())
    # Corrupt all event bits. This need not negate log odds. Restore the bits,
    # compute from the corrected counts and never reuse original predictions.
    bad = 16 - grid
    corrupt = posterior(segment(terms, bad))
    restored = posterior(segment(terms, 16 - bad))
    recover = float(abs(pred - restored).max())
    if symmetric > 1e-12 or recover != 0:
        raise ArithmeticError("Orientation or restoration mismatch")
    delta = abs(pred - corrupt).max(axis=(1, 2, 3))
    return values, delta, symmetric, recover


def study(terms, failed, grid, joint, lower):
    if terms.shape != (64, len(ARMS), 5, 3, 2) or failed.shape != (64,):
        raise ValueError("Missing R5624 heads")
    unique, inverse = np.unique(terms.reshape(-1, 2), axis=0, return_inverse=True)
    values, changes = [], []
    sym = restore = 0.0
    for start in range(0, len(unique), 32):
        result, delta, orientation, recovered = inspect(
            unique[start : start + 32], grid, joint
        )
        sym, restore = max(sym, orientation), max(restore, recovered)
        values.append(result)
        changes.append(delta)
    shape = terms.shape[:-1]
    by = np.concatenate(values)[inverse].reshape(*shape, 3, len(FIELDS))
    diff = np.concatenate(changes)[inverse].reshape(shape)
    risk = (by * TIMING[:, None]).sum(-2)
    if (risk[..., :2] < lower[:2] - 1e-12).any():
        raise ArithmeticError("Risk below exact posterior")
    avg = risk.mean((2, 3))
    hidden, direct = avg[:, 0], avg[:, ARMS.index("counts")]
    improve = (
        (hidden[:, 0] < hidden[:, 2:4].min(-1))
        & (hidden[:, 1] < hidden[:, 4])
        & ~failed
    )
    win = (hidden[:, :2] < direct[:, :2]).all(-1) & ~failed
    flags = np.stack([improve, win, improve & win], axis=-1)
    summary = {
        "counts": dict(zip(GATES, flags.sum(0).tolist(), strict=True)),
        "failed": int(failed.sum()),
        "mean": avg.mean(0).tolist(),
        "byTiming": by.mean((0, 2, 3)).tolist(),
        "maxOrientationError": sym,
        "maxRestoreError": restore,
        "maxCorruptionChange": diff.max((0, 2, 3)).tolist(),
        "hiddenMinusCounts": (hidden - direct).mean(0).tolist(),
        "improved": int(improve.sum()) >= 60,
        "pass": int(flags[:, 2].sum()) >= 60,
    }
    return summary, {
        "terms": terms,
        "scores": risk,
        "byTiming": by,
        "flags": flags,
        "failed": failed,
        "corruption": diff,
    }


def report():
    io = ref.io
    if io.sha(SRC) != LOCK or json.loads(SRC.read_text())["raw"] != io.sha(
        SRC.with_suffix(".npz")
    ):
        raise ValueError("Changed source training")
    grid, joint = population()
    z = segment(oracle()[None], grid)
    truth = joint / joint.sum((1, 2), keepdims=True)
    np.testing.assert_allclose(posterior(z)[0], truth, rtol=0, atol=1e-13)
    by = score(z, truth[None], joint)[0]
    lower = TIMING @ by
    doc = {
        "run": 5627,
        "registration": REG,
        "source": LOCK,
        "arms": ARMS,
        "fields": FIELDS,
        "gates": GATES,
        "timing": ["none", "afterFirst", "afterSecond"],
        "prior": TIMING.tolist(),
        "oracle": lower.tolist(),
        "oracleByTiming": by.tolist(),
        "axes": {
            "scores": "repeat arm writer rotation field",
            "byTiming": "repeat arm writer rotation trueTiming field",
            "terms": "repeat arm writer rotation event(discrepancy,agreement)",
            "joint": "grid timing current",
            "modeAccuracy": "argmax timing accuracy, ties to lower index",
            "mean": "arm field",
            "summaryByTiming": "arm trueTiming field",
            "corruption": "max posterior change after reversing all bits, per repeat arm writer rotation",
        },
    }
    raw = {"grid": grid, "joint": joint, "posterior": truth}
    with np.load(SRC.with_suffix(".npz")) as data:
        np.testing.assert_array_equal(data["arms"], ARMS)
        for name in MODELS:
            doc[name], results = study(
                data[name + "_terms"], data[name + "_failed"], grid, joint, lower
            )
            raw.update({name + "_" + k: v for k, v in results.items()})
            print(name, doc[name]["counts"], flush=True)
    np.testing.assert_allclose(
        raw["qwen_scores"][:, 6], raw["gemma_scores"][:, 6], rtol=0, atol=1e-12
    )
    doc["joint"] = dict(
        zip(
            GATES, (raw["qwen_flags"] & raw["gemma_flags"]).sum(0).tolist(), strict=True
        )
    )
    for field in ("improved", "pass"):
        doc[field] = all(doc[m][field] for m in MODELS)
    return doc, raw


def save(doc, raw):
    doc["raw"] = ref.io.write_arrays(
        RAW, registration=REG, run=5627, fields=FIELDS, gates=GATES, arms=ARMS, **raw
    )
    data = (
        json.dumps(doc, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(data)
    if data != DEST.read_text():
        raise ValueError("Reproduction mismatch")
    print(ref.io.sha(DEST))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    save(*report())
