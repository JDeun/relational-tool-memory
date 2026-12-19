"""R4314-4328. Does learning with the release rule improve on applying it later?"""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_paired_readers as paired
import rtm_carry_online_budget_trace_mixture_score as prev
import rtm_carry_online_budget_trace_release as train
import torch

dual = train.dual
trace = prev.trace
study = trace.study
score = trace.score
SEEDS = tuple(range(432801, 432807))
METHODS = (
    "internal",
    "direct",
    "mixed",
    "mlp",
    "linearized",
    "relationOff",
    "first",
    "noConflict",
    "R4276Forward",
    "R4296",
    "R4164",
)
CONTROL = study.ROOT / "rtm-autoresearch-4296-trace-mixture.json"
LOCK = "647cc094f76b9178e0cb2387521669a00b9c35b3db9d6998c9869dc9584f5c33"


def inputs(check):
    assert study.sha(CONTROL) == LOCK
    old = json.loads(CONTROL.read_text())
    features, ref, z, orig, weights, _ = prev.inputs(False)
    assert weights == old["weights"] and old["control"] == study.sha(prev.CONTROL)
    (batch, locks, doc), info = train.material()
    key = dual.base.batch_key(batch)
    for k in features:
        np.testing.assert_array_equal(features[k], doc[k])
    prior = study.ROOT / "rtm-autoresearch-4164-exposure-score.json"
    assert study.sha(prior) == trace.base.LOCKS["4164-exposure-score"]
    centered = json.loads(prior.read_text())
    with np.load(dual.fit.base.rank.PATH) as f:
        h = f["h"] / f["scale"]
    paths = []
    out = []
    signals = []
    for i, seed in enumerate(dual.train.SEEDS):
        src = study.factor.exposure.output(seed)
        assert study.sha(src) == centered["weights"][i]
        with np.load(src) as c:
            signals.append(np.tanh(c["scores"][0]))
        path = trace.base.train.output(seed) if check else train.output(seed)
        with np.load(path) as f:
            assert (
                int(f["seed"]) == seed
                and f["ordinary"].tolist() == [6, 0]
                and f["audit"].max() < 1e-8
            )
            np.testing.assert_array_equal(
                f["order"].ravel(), np.random.default_rng(seed).permutation(2560)
            )
            np.testing.assert_array_equal(f["slots"], dual.SLOTS)
            np.testing.assert_array_equal(f["training"], locks)
            np.testing.assert_array_equal(
                f["batch"][:2] if check else f["batch"], key[:2] if check else key
            )
            dual.verify(f, features["x"], h)
            out.append(1 + np.tanh(f["scores"].clip(max=0)))
        paths.append(study.sha(path))
    return (
        features,
        ref,
        old,
        centered,
        (np.stack(out), orig, z[:, 0], np.stack(signals)),
        paths,
        info,
    )


def gains(panel, i, t, features, readers, table):
    n, p, q, _, y, v, *_ = panel
    num, lock = score.factor.alignment.SOURCES[i]
    source = study.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
    assert study.sha(source) == lock
    with np.load(source) as f:
        steps, flips = f["steps"], f["flips"]
    a = p[t]
    ab = score.study.cross_predictions(i)[0, t]
    d = ab + 0.8 * (q[t] - ab) - a
    h = trace.conflict(d)
    u = steps[:, 5] + 2
    valid = v > u
    np.testing.assert_array_equal(v, steps[:, 6])
    np.testing.assert_array_equal(features[f"{n}_refresh_use"], valid)
    first = features[f"{n}_initial_index"].reshape(2, 256, 9)[t]
    last = first.copy()
    last[valid] = features[f"{n}_refresh_index"].reshape(2, -1, 9)[t]
    time = np.arange(64)
    late = valid[:, None, None] & (time >= v[:, None, None])
    index = np.where(late, last[..., None], first[..., None])
    side = (d < 0).astype(int)
    new, old, mixture, centered = readers
    z = new[:, :, index, side]
    released = h + (1 - h) * z
    np.testing.assert_allclose(released, z + h * (1 - z), atol=1e-15, rtol=0)
    assert (released[:, 5] == 1).all()
    prior = 1 + (1 - h) * old[:, index, side]
    mix = mixture[:, index, side]
    adaptive = mix[..., 0] + h * (mix[..., 1] - mix[..., 0])
    age = (time - np.where(late, v[:, None, None], u[:, None, None])).clip(0)
    base = table[2 * (age + 64 * late) + (d > 0)]
    signal = centered[:, index, side]
    reference = base * (1 - abs(signal)) + np.maximum(signal, 0)
    rates = np.concatenate(
        [
            released,
            np.stack([np.zeros_like(prior), z[:, 0], prior, adaptive, reference], 1),
        ],
        1,
    )
    assert rates.min() >= 0 and rates.max() <= 1
    pred = a + d * rates
    audit = trace.prefix.audit(np.moveaxis(pred, (0, 1), (-2, -1)), steps, flips)
    assert audit[0] > 0 and audit[1] < 1e-10, audit
    e = y[:, None, :] - a
    values = e**2 - (y[:, None, :] - pred) ** 2
    np.testing.assert_allclose(
        values, 2 * e * d * rates - (d * rates) ** 2, atol=2e-15, rtol=0
    )
    return values.mean(0), audit


def report(check):
    features, ref, old, centered, readers, paths, info = inputs(check)
    assert study.sha(study.old.TABLE) == study.old.TABLE_LOCK
    table = np.array(
        json.loads(study.old.TABLE.read_text())["development"]["direction"]["beta"]
    )

    def validate(tag, row):
        run, rest = tag.split("/", 1)
        raw = ref["rows"][tag]["gains"]
        original = centered["trials"][run]["rows"][rest]
        expected = [raw[2], 0, raw[7], old["rows"][tag][0], original[0]]
        if check:
            np.testing.assert_allclose(
                row[[0, 1, 7]], [raw[7], raw[8], raw[0]], atol=2e-15, rtol=0
            )
        return float(abs(row[[5, 6, 8, 9, 10]] - expected).max())

    doc = paired.evaluate(
        METHODS,
        SEEDS,
        lambda panel, i, t: gains(panel, i, t, features, readers, table),
        validate,
    )
    return {
        "run": 4328,
        "registration": train.REGISTER,
        "weights": paths,
        "training": info,
        "control": LOCK,
        **doc,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    torch.set_num_threads(1)
    check = p.parse_args().check
    if check:
        print("R4276 forward fixture", report(True)["maxError"])
    else:
        print(json.dumps(report(False), indent=2, sort_keys=True, allow_nan=False))
