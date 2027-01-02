"""R4437-4452. Route discounts by disagreement between posterior contributions."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_posterior_selective_score as prior
import torch

study = prior.study
score = prior.score
dual = prior.dual
REGISTER = "a00cd58f0bd4610c11958a47a3632616a5006e04"
SOURCE = study.ROOT / "rtm-autoresearch-4388-posterior-selective.json"
LOCK = "d06f1d6cebf874cc120cbefb5f853846413a5f6b67be393db62b2f337ba272d3"
METHODS = (
    "internal",
    "direct",
    "mixed",
    "mlp",
    "linearized",
    "relationOff",
    "untied",
    "fitted",
    "reverse",
    "both",
    "cause",
    "within",
    "first",
    "fixed",
    "R4164",
)
SEEDS = tuple(range(445201, 445207))


def conflict(a, b, ab, ba):
    c = ((ba - a) + (b - ab)) * 0.5
    w = ((ab - a) + (b - ba)) * 0.5
    np.testing.assert_allclose(c + w, b - a, atol=1e-15, rtol=0)
    return ((c > 1e-10) & (w < -1e-10)) | ((w > 1e-10) & (c < -1e-10))


def fit():
    data, _ = dual.fit.inputs()
    pieces = []
    for i in range(5):
        u = data["arrival"][i]
        with np.load(dual.base.calibration.past.output(i)) as f:
            ab, ba = np.where(
                np.arange(64) >= u[None, None, :, None, None], f["cross"], 0.0
            )
        a = data["first"][i]
        b = data["second"][i]
        mask = conflict(a, b, ab, ba)
        delta = np.where(mask, ab, ba) - b
        e = data["targets"][i, None, :, None, :] - b
        w = data["weight"][i, :, 0, ..., None]
        for j, flag in enumerate((mask, ~mask)):
            take = flag & (delta != 0) & (w > 0)
            pieces.append((j, delta[take], e[take], np.broadcast_to(w, b.shape)[take]))
    result = []
    for j in range(2):
        d, e, w = [
            np.concatenate(rows)
            for rows in zip(*(v[1:] for v in pieces if v[0] == j), strict=True)
        ]
        num = float((d * e * w).sum())
        den = float((d**2 * w).sum())
        frac = float(np.clip(num / den, 0, 1)) if den > 0 else 0.0

        def val(z, d=d, e=e, w=w):
            return float((w * (e - z * d) ** 2).sum())

        for z in (0, 0.125, 0.5, 1):
            assert val(z) >= val(frac) - 1e-11
            assert (
                abs(val(z) - val(frac) - (z - frac) * ((z + frac) * den - 2 * num))
                < 1e-10
            )
        result.append({"count": len(d), "fraction": frac, "den": den, "num": num})
    return result


def gains(panel, i, t, features, readers, table, activity, coef):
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

    gate = conflict(a, q[t], ab, ba)
    x = ab - q[t]
    z = ba - q[t]
    rule = q[t] + np.where(gate, coef[0] * x, coef[1] * z)
    new, centered, _ = readers
    age = (time - np.where(late, v[:, None, None], u[:, None, None])).clip(0)
    base = table[2 * (age + 64 * late) + (d > 0)]
    total = np.zeros((len(METHODS), *a.shape))
    audits = []
    for logits, sig in zip(new, centered, strict=True):
        signal = sig[index, side]
        reference = base * (1 - abs(signal)) + np.maximum(signal, 0)
        l = -np.tanh(logits[:, :, 0].clip(max=0))[:, index]
        r = -np.tanh(logits[:, :, 1].clip(max=0))[:, index]
        ca = q[t] + l * x
        wi = q[t] + r * z
        routed = np.where(gate, ca, wi)
        reverse = np.where(gate, wi[0], ca[0])
        np.testing.assert_array_equal(routed[5], q[t])
        np.testing.assert_allclose(
            routed[0] + reverse, ca[0] + wi[0], atol=1e-15, rtol=0
        )
        both = l[0] * (r[0] * a + (1 - r[0]) * ab) + (1 - l[0]) * (
            r[0] * ba + (1 - r[0]) * q[t]
        )
        other = np.stack(
            [rule, reverse, both, ca[0], wi[0], a, a + d, a + d * reference]
        )
        pred = np.concatenate([routed, other])
        chk = prior.trace.prefix.audit(np.moveaxis(pred, 0, -1), steps, flips)
        assert chk[0] > 0 and chk[1] < 1e-10, chk
        audits.append(chk)
        total += (y[:, None, :] - a) ** 2 - (y[:, None, :] - pred) ** 2
    total /= len(new)
    np.testing.assert_allclose(
        total[0] + total[8], total[10] + total[11], atol=1e-15, rtol=0
    )
    for j, env in enumerate(("usual", "shifted")):
        sl = slice(128 * j, 128 * (j + 1))
        vals = np.stack(
            [
                gate,
                gate * total[0],
                (~gate) * total[0],
                gate * (total[0] - total[5]),
                (~gate) * (total[0] - total[5]),
            ]
        )
        vals = (vals[:, sl] * panel[3][t, sl, :, None]).sum(-2)
        for part, mask in activity["masks"][i][2].items():
            key = f"{n}/{env}/{score.factor.seal.SCHEDULES[t]}/{part}"
            activity[key] = vals[:, mask[sl]].mean(1).tolist()
    return total, [audits[0][0], max(e for _, e in audits)]


def report():
    assert study.sha(SOURCE) == LOCK
    ref = json.loads(SOURCE.read_text())
    features, _, readers, paths, altpaths, _ = prior.inputs(False)
    assert paths == ref["weights"] and altpaths == ref["untied"]
    assert study.sha(study.old.TABLE) == study.old.TABLE_LOCK
    table = np.array(
        json.loads(study.old.TABLE.read_text())["development"]["direction"]["beta"]
    )
    activity = {"masks": list(score.study.old.metadata())}
    rule = fit()
    coef = [r["fraction"] for r in rule]

    def validate(tag, row):
        raw = np.array(ref["rows"][tag])
        f, p, q, x, z = activity[tag]
        assert 0 <= f <= 1 + 1e-14
        err = abs(row[[5, 9, 10, 11, 12, 13, 14]] - raw[[5, 0, 8, 7, 6, 9, 11]])
        return max(
            float(err.max()),
            abs(float(row[0]) - p - q),
            abs(float(row[0] - row[5]) - x - z),
        )

    doc = prior.paired.evaluate(
        METHODS,
        SEEDS,
        lambda panel, i, t: gains(
            panel, i, t, features, readers, table, activity, coef
        ),
        validate,
    )
    del activity["masks"]
    return {
        "run": 4452,
        "registration": REGISTER,
        "source": LOCK,
        "fitted": rule,
        "contributions": activity,
        **doc,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        a = np.full(5, 0.5)
        np.testing.assert_array_equal(
            conflict(
                a,
                a,
                np.array([0.4, 0.6, 0.5, 0.5, 0.5]),
                np.array([0.6, 0.4, 0.5, 0.5 + 1e-11, 0.5 + 1e-8]),
            ),
            [True, True, False, False, True],
        )
        print(fit())
    else:
        print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
