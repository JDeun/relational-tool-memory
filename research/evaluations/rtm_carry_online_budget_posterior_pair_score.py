"""R4345-4352. Paired posterior updates with matched one-factor ablations."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_paired_readers as paired
import rtm_carry_online_budget_posterior_pair as train
import rtm_carry_online_budget_trace_release_score as prev
import torch

dual = train.dual
trace = prev.trace
study = trace.study
score = trace.score
SEEDS = tuple(range(435201, 435207))
METHODS = (
    "internal",
    "direct",
    "mixed",
    "mlp",
    "linearized",
    "relationOff",
    "first",
    "noCause",
    "noWithin",
    "global",
    "untied",
    "R4164",
    "R4328",
)
CONTROL = study.ROOT / "rtm-autoresearch-4328-trace-release.json"
LOCK = "8f5549ce185eaca9f2b22507909dd79ce6879e37d8e945abc539c41e97490a99"


def inputs(check):
    assert study.sha(CONTROL) == LOCK
    old = json.loads(CONTROL.read_text())
    (batch, locks, features), info = train.material()
    key = dual.base.batch_key(batch)
    altpaths = []
    rel = []
    x = features["x"].reshape(-1, 16)
    initial = train.untied.compact(dual.initial("direct")).numpy()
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
            values = f["scores"]
            if check:
                extra = values[1]
            else:
                alt = train.alt("posterior", seed)
                altpaths.append(study.sha(alt))
                with np.load(alt) as g:
                    assert int(g["seed"]) == seed and str(g["arm"]) == "posterior"
                    assert (
                        str(g["source"]) == study.sha(path) and g["audit"].max() < 1e-10
                    )
                    np.testing.assert_array_equal(g["order"], f["order"])
                    np.testing.assert_array_equal(g["initial"], initial)
                    extra = g["scores"]
                    expected = np.einsum(
                        "bi,kij,bj->bk", x[:, :8], g["weights"], x[:, 8:]
                    )
                    np.testing.assert_allclose(extra, expected, atol=1e-12, rtol=0)
            out.append(np.concatenate([values, extra[None]]))
        paths.append(study.sha(path))
        release = prev.train.output(seed)
        assert study.sha(release) == old["weights"][i]
        with np.load(release) as g:
            rel.append(1 + np.tanh(g["scores"][0].clip(max=0)))
    return (
        features,
        old,
        (np.stack(out), np.stack(signals), np.stack(rel)),
        paths,
        altpaths,
        info,
    )


def gains(panel, i, t, features, readers, table, grid):
    n, p, q, _, y, v, *_ = panel
    num, lock = score.factor.alignment.SOURCES[i]
    source = study.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
    assert study.sha(source) == lock
    with np.load(source) as f:
        steps, flips = f["steps"], f["flips"]
    a = p[t]
    ab, ba = score.study.cross_predictions(i)[:, t]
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

    new, centered, release = readers
    age = (time - np.where(late, v[:, None, None], u[:, None, None])).clip(0)
    base = table[2 * (age + 64 * late) + (d > 0)]

    def mix(l, r):
        pred = (1 - l) * ((1 - r) * a + r * ab) + l * ((1 - r) * ba + r * q[t])
        poly = a + l * (ba - a) + r * (ab - a) + l * r * (q[t] - ba - ab + a)
        np.testing.assert_allclose(pred, poly, atol=2e-15, rtol=0)
        return pred

    total = np.zeros((len(METHODS), *a.shape))
    audit = []
    for logits, sig, rel in zip(new, centered, release, strict=True):
        signal = sig[index, side]
        reference = base * (1 - abs(signal)) + np.maximum(signal, 0)
        retained = h + (1 - h) * rel[index, side]
        left = 1 / (1 + 0.25 * np.exp(-2 * logits[:, :, 0][:, index]))
        right = 1 + np.tanh(logits[:, :, 1].clip(max=0)[:, index])
        assert (left[5] == 0.8).all() and (right[5] == 1).all()
        pair = mix(left, right)
        np.testing.assert_allclose(pair[5], a + d, atol=2e-15, rtol=0)
        rest = np.stack(
            [
                a,
                mix(0.8, right[0]),
                mix(left[0], 1),
                mix(*grid),
                pair[6],
                a + d * reference,
                a + d * retained,
            ]
        )
        pred = np.concatenate([pair[:6], rest])
        chk = trace.prefix.audit(np.moveaxis(pred, 0, -1), steps, flips)
        assert chk[0] > 0 and chk[1] < 1e-10, chk
        audit.append(chk)
        total += (y[:, None, :] - a) ** 2 - (y[:, None, :] - pred) ** 2
    assert len({k for k, _ in audit}) == 1
    return total / len(new), [audit[0][0], max(e for _, e in audit)]


def report(check):
    features, old, readers, paths, altpaths, info = inputs(check)
    assert study.sha(study.old.TABLE) == study.old.TABLE_LOCK
    table = np.array(
        json.loads(study.old.TABLE.read_text())["development"]["direction"]["beta"]
    )
    grid = info["grid"]["pair"]

    def validate(tag, row):
        raw = np.array(old["rows"][tag])
        if check:
            assert row[1] == row[10]
        return float(abs(row[[5, 6, 11, 12]] - raw[[5, 6, 10, 0]]).max())

    doc = paired.evaluate(
        METHODS,
        SEEDS,
        lambda panel, i, t: gains(panel, i, t, features, readers, table, grid),
        validate,
    )
    return {
        "run": 4352,
        "registration": train.REGISTER,
        "weights": paths,
        "untied": altpaths,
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
        print("R4264 input fixture", report(True)["maxError"])
    else:
        print(json.dumps(report(False), indent=2, sort_keys=True, allow_nan=False))
