"""R4463-4476. Score fitted defaults against history corrections and both ablations."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_paired_readers as paired
import rtm_carry_online_budget_posterior_routed as train
import torch

route = train.route
dual = train.dual
trace = route.prior.trace
study = trace.study
score = trace.score
SEEDS = tuple(range(447601, 447607))
METHODS = (
    "internal",
    "direct",
    "mixed",
    "mlp",
    "linearized",
    "relationOff",
    "untied",
    "noConflictCorrection",
    "noOtherCorrection",
    "full",
    "first",
    "fixed",
    "R4164",
    "R4388",
    "R4452",
)
CONTROL = study.ROOT / "rtm-autoresearch-4452-posterior-route.json"
LOCK = "327a369dd0c3caa939b3bc87b3b8e8ee84bf2a19400f4ee1c5e9ffe39796ba5f"


def inputs(check):
    assert study.sha(CONTROL) == LOCK
    old = json.loads(CONTROL.read_text())
    assert study.sha(route.SOURCE) == route.LOCK == old["source"]
    selective = json.loads(route.SOURCE.read_text())
    (batch, locks, features), info = train.material()
    key = dual.base.batch_key(batch)
    assert info["fit"] == old["fitted"]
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
        path = train.prior.output(seed) if check else train.output(seed)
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
                alt = train.alt("routed", seed)
                altpaths.append(study.sha(alt))
                with np.load(alt) as g:
                    assert int(g["seed"]) == seed and str(g["arm"]) == "routed"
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
        release = train.prior.output(seed)
        assert study.sha(release) == selective["weights"][i]
        with np.load(release) as g:
            rel.append(g["scores"][0])
    return (
        features,
        old,
        (np.stack(out), np.stack(signals), np.stack(rel)),
        paths,
        altpaths,
        info,
    )


def gains(panel, i, t, features, readers, table, coef, check):
    n, p, q, _, y, v, *_ = panel
    num, lock = score.factor.alignment.SOURCES[i]
    source = study.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
    assert study.sha(source) == lock
    with np.load(source) as f:
        steps, flips = f["steps"], f["flips"]
    a = p[t]
    ab, ba = score.study.cross_predictions(i)[:, t]
    d = ab + 0.8 * (q[t] - ab) - a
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
    gate = route.conflict(a, q[t], ab, ba)
    age = (time - np.where(late, v[:, None, None], u[:, None, None])).clip(0)
    base = table[2 * (age + 64 * late) + (d > 0)]
    total = np.zeros((len(METHODS), *a.shape))
    audits = []
    for logits, sig, rel in zip(new, centered, release, strict=True):
        signal = sig[index, side]
        reference = base * (1 - abs(signal)) + np.maximum(signal, 0)
        l, r = np.moveaxis(-np.tanh(rel[index].clip(max=0)), -1, 0)
        both = l * (r * a + (1 - r) * ab) + (1 - l) * (r * ba + (1 - r) * q[t])
        previous = np.where(gate, q[t] + l * (ab - q[t]), q[t] + r * (ba - q[t]))
        z = np.tanh(logits)
        corrected = coef * (1 - abs(z)) + np.maximum(z, 0)
        assert corrected.min() >= 0 and corrected.max() <= 1
        np.testing.assert_allclose(
            corrected,
            coef
            + train.correction(
                torch.from_numpy(logits), torch.from_numpy(coef)
            ).numpy(),
            atol=5e-16,
            rtol=0,
        )
        c = corrected[:, :, 0][:, index]
        w = corrected[:, :, 1][:, index]
        out = q[t] + np.where(gate, c * (ab - q[t]), w * (ba - q[t]))
        off = out[5]
        np.testing.assert_allclose(
            off,
            q[t] + np.where(gate, coef[0] * (ab - q[t]), coef[1] * (ba - q[t])),
            atol=1e-15,
            rtol=0,
        )
        if check:
            assert (out[1] == out[6]).all()
        rest = np.stack(
            [
                np.where(gate, off, out[0]),
                np.where(gate, out[0], off),
                q[t],
                a,
                a + d,
                a + d * reference,
                both,
                previous,
            ]
        )
        pred = np.concatenate([out, rest])
        chk = trace.prefix.audit(np.moveaxis(pred, 0, -1), steps, flips)
        assert chk[0] > 0 and chk[1] < 1e-10, chk
        audits.append(chk)
        total += (y[:, None, :] - a) ** 2 - (y[:, None, :] - pred) ** 2
    total /= len(new)
    np.testing.assert_allclose(
        total[0] + total[5], total[7] + total[8], atol=1e-15, rtol=0
    )
    return total, [audits[0][0], max(e for _, e in audits)]


def report(check):
    features, old, readers, paths, altpaths, info = inputs(check)
    assert study.sha(study.old.TABLE) == study.old.TABLE_LOCK
    table = np.array(
        json.loads(study.old.TABLE.read_text())["development"]["direction"]["beta"]
    )
    coef = np.array([r["fraction"] for r in info["fit"]])

    def validate(tag, row):
        raw = np.array(old["rows"][tag])
        if check:
            assert row[1] == row[6]
        return float(
            abs(row[[5, 9, 10, 11, 12, 13, 14]] - raw[[7, 5, 12, 13, 14, 9, 0]]).max()
        )

    doc = paired.evaluate(
        METHODS,
        SEEDS,
        lambda panel, i, t: gains(panel, i, t, features, readers, table, coef, check),
        validate,
    )
    return {
        "run": 4476,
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
        print("R4388 input fixture", report(True)["maxError"])
    else:
        print(json.dumps(report(False), indent=2, sort_keys=True, allow_nan=False))
