"""R4411-4424. Joint projection, matched controls and history assignment."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_paired_readers as paired
import rtm_carry_online_budget_posterior_exchange as swap
import rtm_carry_online_budget_posterior_projected as train
import rtm_carry_online_budget_trace_release_score as prev
import torch

dual = train.dual
trace = prev.trace
study = trace.study
score = trace.score
SEEDS = tuple(range(442401, 442407))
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
    "fixed",
    "untied",
    "R4164",
    "R4388",
)
CONTROL = study.ROOT / "rtm-autoresearch-4388-posterior-selective.json"
LOCK = "d06f1d6cebf874cc120cbefb5f853846413a5f6b67be393db62b2f337ba272d3"
EXCHANGE = study.ROOT / "rtm-autoresearch-4400-posterior-exchange.json"
EXCHANGE_LOCK = "4bb532c28845bfeeebf1ae7db90c257529bf51d392446a1c9cac474a3dda6d6a"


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
                alt = train.alt("projected", seed)
                altpaths.append(study.sha(alt))
                with np.load(alt) as g:
                    assert int(g["seed"]) == seed and str(g["arm"]) == "projected"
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
        assert study.sha(release) == old["weights"][i]
        with np.load(release) as g:
            assert np.flatnonzero(g["batch"] != key).tolist() == [2]
            with np.load(path) as z:
                np.testing.assert_array_equal(z["order"], g["order"])
            rel.append(g["scores"][0])
    return (
        features,
        old,
        (np.stack(out), np.stack(signals), np.stack(rel)),
        paths,
        altpaths,
        info,
    )


def gains(panel, i, t, features, readers, table, activity):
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
    age = (time - np.where(late, v[:, None, None], u[:, None, None])).clip(0)
    base = table[2 * (age + 64 * late) + (d > 0)]

    def mix(l, r):
        pred = (1 - l) * ((1 - r) * a + r * ab) + l * ((1 - r) * ba + r * q[t])
        poly = a + l * (ba - a) + r * (ab - a) + l * r * (q[t] - ba - ab + a)
        np.testing.assert_allclose(pred, poly, atol=2e-15, rtol=0)
        return pred

    total = np.zeros((len(METHODS), *a.shape))
    audit = []
    counts = np.zeros((2, 256, 64, 2))
    for logits, sig, rel in zip(new, centered, release, strict=True):
        signal = sig[index, side]
        reference = base * (1 - abs(signal)) + np.maximum(signal, 0)
        previous = mix(
            1 + np.tanh(rel[:, 0].clip(max=0)[index]),
            1 + np.tanh(rel[:, 1].clip(max=0)[index]),
        )
        left = 1 + np.tanh(logits[:, :, 0].clip(max=0)[:, index])
        right = 1 + np.tanh(logits[:, :, 1].clip(max=0)[:, index])
        assert (left[5] == 1).all() and (right[5] == 1).all()
        pair = mix(left, right)
        np.testing.assert_allclose(pair[5], q[t], atol=2e-15, rtol=0)
        rest = np.stack(
            [
                a,
                mix(1, right[0]),
                mix(left[0], 1),
                a + d,
                pair[6],
                a + d * reference,
                previous,
            ]
        )
        # Nonzero marginal range with the other fraction held at its current value.
        influence = [
            (1 - right[0]) * (ba - a) + right[0] * (q[t] - ab),
            (1 - left[0]) * (ab - a) + left[0] * (q[t] - ba),
        ]
        for axis, rate in enumerate((left[0], right[0])):
            relevant = influence[axis] != 0
            mass = panel[3][t, ..., None] * relevant
            counts[axis, :, :, 0] += (mass * (rate < 1)).sum(1)
            counts[axis, :, :, 1] += mass.sum(1)
        pred = np.concatenate([pair[:6], rest])
        chk = trace.prefix.audit(np.moveaxis(pred, 0, -1), steps, flips)
        assert chk[0] > 0 and chk[1] < 1e-10, chk
        audit.append(chk)
        total += (y[:, None, :] - a) ** 2 - (y[:, None, :] - pred) ** 2
    assert len({k for k, _ in audit}) == 1
    for j, env in enumerate(("usual", "shifted")):
        sl = slice(j * 128, (j + 1) * 128)
        for part, mask in activity["masks"][i][2].items():
            key = f"{n}/{env}/{score.factor.seal.SCHEDULES[t]}/{part}"
            numden = counts[:, sl][:, mask[sl]].sum(1) / len(new)
            assert (numden[:, 0] <= numden[:, 1]).all()
            activity[key] = numden.tolist()
    return total / len(new), [audit[0][0], max(e for _, e in audit)]


def assignment(doc, features, readers, old):
    assert study.sha(EXCHANGE) == EXCHANGE_LOCK
    reference = json.loads(EXCHANGE.read_text())["arms"]["4388"]
    assert reference["source"] == LOCK
    discount = -np.tanh(readers[0][:, :2].clip(max=0))
    rows = {}
    errors = []
    meta = list(score.study.old.metadata())
    for i, panel in enumerate(score.prior.panels()):
        n = panel[0]
        assert n == meta[i][0] == score.factor.RUNS[i]
        for t, s in enumerate(score.factor.seal.SCHEDULES):
            result = swap.panel_effects(panel, i, t, features, discount)
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(j * 128, j * 128 + 128)
                for part, mask in meta[i][2].items():
                    key = f"{n}/{env}/{s}/{part}"
                    z = result[:, sl][:, mask[sl]].mean(1)
                    source = doc["rows"][key]
                    for ref in (
                        np.array(source[:2]) - source[5],
                        z[:, 1] - z[:, 2] + z[:, 3],
                        z[:, 8] + z[:, 9],
                    ):
                        errors.append(float(abs(z[:, 0] - ref).max()))
                    rows[key] = z.tolist()
    assert rows.keys() == reference["rows"].keys() and max(errors) < 2e-15
    diagnostics = {}
    for part in ("all", "returnedFault"):
        stats = []
        for n in score.factor.RUNS:
            p = []
            for key, z in rows.items():
                if key.startswith(f"{n}/") and key.endswith("/" + part):
                    p.append(
                        [
                            z[0][3],
                            z[0][3] - z[1][3],
                            z[0][3] - reference["rows"][key][0][3],
                        ]
                    )
            stats.append(p)
        vals = np.array(stats)
        assert vals.shape == (3, 4, 3)
        wins = (vals > 0).sum((0, 1))
        avg = vals.mean(1)
        diagnostics[part] = {
            "wins": wins.tolist(),
            "trialMeans": avg.tolist(),
            "supported": bool((wins[:2] >= 8).all() and (avg[:, :2] > 0).all()),
        }
    return {
        "reference": EXCHANGE_LOCK,
        "fields": swap.FIELDS,
        "rows": rows,
        "diagnostics": diagnostics,
        "priorFullWins": old["wins"]["relationOff"],
        "maxError": max(errors),
        "support": all(r["supported"] for r in diagnostics.values()),
    }


def report(check):
    features, old, readers, paths, altpaths, info = inputs(check)
    assert study.sha(study.old.TABLE) == study.old.TABLE_LOCK
    table = np.array(
        json.loads(study.old.TABLE.read_text())["development"]["direction"]["beta"]
    )
    activity = {"masks": list(score.study.old.metadata())}

    def validate(tag, row):
        raw = np.array(old["rows"][tag])
        if check:
            assert row[1] == row[10]
            np.testing.assert_allclose(row[:10], raw[:10], atol=2e-15, rtol=0)
        return float(abs(row[[5, 6, 9, 11, 12]] - raw[[5, 6, 9, 11, 0]]).max())

    doc = paired.evaluate(
        METHODS,
        SEEDS,
        lambda panel, i, t: gains(panel, i, t, features, readers, table, activity),
        validate,
    )
    del activity["masks"]
    assert set(activity) == set(doc["rows"])
    return {
        "run": 4424,
        "assignment": assignment(doc, features, readers, old),
        "discountedAndExposed": activity,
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
