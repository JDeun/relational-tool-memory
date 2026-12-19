"""R4551–4564. Test whether differences in trust improve recovery on old histories."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_paired_readers as paired
import rtm_carry_online_budget_posterior_innovation as train
import rtm_carry_online_budget_trace_release_score as prev
import torch

dual = train.dual
trace = prev.trace
study = trace.study
score = trace.score
SEEDS = tuple(range(456401, 456407))
METHODS = (
    "internal",
    "direct",
    "mixed",
    "mlp",
    "linearized",
    "relationOff",
    "untied",
    "first",
    "fixed",
    "R4164",
    "R4388",
    "replace",
    "hold",
)
CONTROL = study.ROOT / "rtm-autoresearch-4388-posterior-selective.json"
LOCK = "d06f1d6cebf874cc120cbefb5f853846413a5f6b67be393db62b2f337ba272d3"


def inputs(check):
    assert study.sha(CONTROL) == LOCK
    old = json.loads(CONTROL.read_text())
    (batch, locks, features), info = train.prior.material()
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
            np.testing.assert_array_equal(f["batch"], key)
            dual.verify(f, features["x"], h)
            values = f["scores"]
            if check:
                extra = values[1]
            else:
                alt = train.alt("innovation", seed)
                altpaths.append(study.sha(alt))
                with np.load(alt) as g:
                    assert int(g["seed"]) == seed and str(g["arm"]) == "innovation"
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

    total = np.zeros((len(METHODS) + 2, *a.shape))
    audit = []
    pre = np.arange(64) < u[:, None, None]
    err = []
    for logits, sig, rel in zip(new, centered, release, strict=True):
        signal = sig[index, side]
        reference = base * (1 - abs(signal)) + np.maximum(signal, 0)

        def update(z):
            l, r = np.moveaxis(1 + np.tanh(np.minimum(z, 0)), -1, 0)
            return mix(l, r)

        old = logits[:, first]
        delta = (logits[:, last] - old) / np.sqrt(2.0)
        raw = np.where(late[..., None], delta[..., None, :], old[..., None, :])
        # Independently reconstruct each unique stage using the training transformation.
        full = np.stack([old, logits[:, last]], 2).transpose(1, 2, 0, 3, 4)
        use = np.stack([np.ones_like(valid), valid], 1)
        changed = train.innovation(
            torch.from_numpy(full[use]), torch.from_numpy(use)
        ).numpy()
        tmp = np.zeros_like(full)
        tmp[use] = changed
        fresh = tmp[:, 1].swapaxes(0, 1)
        np.testing.assert_array_equal(fresh[:, valid], delta[:, valid])
        np.testing.assert_array_equal(tmp[:, 0].swapaxes(0, 1), old)

        selected = update(raw)
        np.testing.assert_allclose(selected[5], q[t], rtol=0, atol=2e-15)
        replace = update(logits[:2, index])
        hold = update(old[:2, ..., None, :])
        control = update(rel[index])
        for v0 in (replace, hold):
            assert not np.where(late, 0.0, selected[:2] - v0).any()
        pred = np.concatenate(
            [
                selected,
                np.stack(
                    [
                        a,
                        a + d,
                        a + d * reference,
                        control,
                        replace[0],
                        hold[0],
                        replace[1],
                        hold[1],
                    ]
                ),
            ]
        )
        err.append(float(abs(np.where(pre, pred - a, 0)).max()))
        chk = trace.prefix.audit(np.moveaxis(pred, 0, -1), steps, flips)
        assert chk[0] > 0 and chk[1] < 1e-10, chk
        audit.append(chk)
        total += (y[:, None, :] - a) ** 2 - (y[:, None, :] - pred) ** 2
    assert max(err) < 1e-14 and len({k for k, _ in audit}) == 1
    total /= len(new)
    for j, env in enumerate(("usual", "shifted")):
        sl = slice(j * 128, (j + 1) * 128)
        for part, mask in activity["masks"][i][2].items():
            key = f"{n}/{env}/{score.factor.seal.SCHEDULES[t]}/{part}"
            sub = mask[sl]
            alt = total[-2:, sl] * panel[3][t, sl, :, None]
            activity[key] = alt.sum(2)[:, sub].mean(-1).tolist()
    return total[:-2], [audit[0][0], max(e for _, e in audit), max(err)]


def report(check):
    features, old, readers, paths, altpaths, info = inputs(check)
    assert study.sha(study.old.TABLE) == study.old.TABLE_LOCK
    table = np.array(
        json.loads(study.old.TABLE.read_text())["development"]["direction"]["beta"]
    )
    activity = {"masks": list(score.study.old.metadata())}

    def validate(tag, row):
        raw = np.asarray(old["rows"][tag])
        diff = abs(row[[5, 7, 8, 9, 10]] - raw[[5, 6, 9, 11, 0]]).max()
        if check:
            assert row[1] == row[6]
            diff = max(diff, abs(row[11] - raw[0]), abs(activity[tag][0] - raw[1]))
        return float(diff)

    doc = paired.evaluate(
        METHODS,
        SEEDS,
        lambda panel, i, t: gains(panel, i, t, features, readers, table, activity),
        validate,
    )
    del activity["masks"]
    assert set(activity) == set(doc["rows"])
    return {
        "run": 4564,
        "training": info,
        "registration": train.REGISTER,
        "weights": paths,
        "untied": altpaths,
        "directReplaceHold": activity,
        "control": LOCK,
        **doc,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    torch.set_num_threads(1)
    check = p.parse_args().check
    if check:
        print("R4388 controls", report(True)["maxError"])
    else:
        print(json.dumps(report(False), sort_keys=True, indent=2, allow_nan=False))
