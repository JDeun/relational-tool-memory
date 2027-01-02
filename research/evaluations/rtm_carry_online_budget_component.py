"""R3589–3595. Fit the two writes to utility of revising the cause distribution."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_calibration as calibration
import rtm_carry_online_budget_factor_score as study
import rtm_carry_online_budget_interval as interval
import rtm_carry_online_budget_rewrite as rewrite
import torch

fit = interval.fit
factor = study.factor
model = fit.model
SEEDS = interval.previous.SEEDS
NAMES = study.prior.reader.METHODS[:6]
PATH = factor.ROOT / "rtm-autoresearch-3589-component-input.npz"


def output(seed):
    return PATH.with_name(f"rtm-autoresearch-{3590 + SEEDS.index(seed)}-component.npz")


def at(values, time):
    return np.take_along_axis(values, time[:, None, :, None, None], axis=-1)[..., 0]


def training():
    d, rows = fit.inputs()
    old, keep, _, _ = interval.batch(d, rows)
    p, q = d["first"][:5], d["second"][:5]
    u, v = d["arrival"][:5], d["nextStep"][:5]
    use = v > u
    parts = []
    locks = []
    for i, n in enumerate(calibration.past.RUNS):
        path = calibration.past.output(i)
        with np.load(path) as f:
            assert (
                int(f["trial"]) == n
                and str(f["predictions"]) == calibration.past.receipt.LOCKS[i]
            )
            parts.append(f["cross"][0])
        locks.append(model.sha(path))
    ab = np.where(np.arange(64) >= u[:, None, :, None, None], np.stack(parts), 0.0)
    assert ab.shape == p.shape
    original = old.numpy().reshape(5, 2, 256, 2, 9, 2, 8)
    features = original.copy()
    mass = study.prior.cause.study.masses()[:5]
    features[..., 0, 4:7] = mass[:, :, :, None]
    for j, time in enumerate((u, np.maximum(u, v))):
        np.testing.assert_array_equal(features[:, :, :, j, :, 1, 2], at(p, time))
        np.testing.assert_array_equal(features[:, :, :, j, :, 1, 3], at(q, time))
        features[:, :, :, j, :, 1, 4] = at(ab - p, time)
    # The left write is identical to R3372. Only column four of the right write changes.
    np.testing.assert_array_equal(features[..., 1, :4], original[..., 1, :4])
    np.testing.assert_array_equal(features[..., 1, 5:], original[..., 1, 5:])
    y = d["targets"][:5, None, :, None, :]
    delta = q - ab
    late = use[..., None] & (np.arange(64) >= v[..., None])
    weights = d["weight"][:5, :, 0]

    def reduce(value):
        per = np.stack(
            [(value * mask[:, None, :, None, :]).sum(-1) for mask in (~late, late)],
            axis=3,
        )
        result = per * weights[:, :, :, None]
        np.testing.assert_allclose(
            result.sum(3), weights * value.sum(-1), rtol=0, atol=1e-14
        )
        return torch.from_numpy(result.reshape(2560, 2, 9))

    b = reduce(2 * (y - ab) * delta)
    a = reduce(delta**2)
    assert not b[~keep].any() and not a[~keep].any()
    alpha = 0.37
    expected = reduce((y - ab) ** 2 - (y - (ab + alpha * delta)) ** 2)
    torch.testing.assert_close(alpha * b - alpha**2 * a, expected, atol=1e-14, rtol=0)
    return (torch.from_numpy(features.reshape(old.shape)), keep, b, a), locks


def inputs():
    groups = rewrite.build()
    tables = []
    indices = {}
    for r, n in enumerate(factor.RUNS):
        ab = study.cross_predictions(r)[0]
        num, lock = factor.alignment.SOURCES[r]
        path = factor.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
        assert model.sha(path) == lock
        with np.load(path) as f:
            steps = f["steps"]
        for stage, time in zip(
            rewrite.STAGES, (steps[:, 5] + 2, steps[:, 6]), strict=True
        ):
            key = f"{n}_{stage}"
            bank, _, use = groups[key]
            x = bank["fixed"].copy()
            start = np.take_along_axis(ab, time[None, :, None, None], axis=-1)[..., 0][
                :, use
            ]
            np.testing.assert_allclose(
                x[:, 12], x[:, 11] - x[:, 10], atol=1e-14, rtol=0
            )
            x[:, 12] = start.ravel() - x[:, 10]
            assert abs(x[:, 12]).max() <= 1 + 1e-12
            tables.append(x)
            indices[key + "_use"] = use
    unique, idx = np.unique(np.concatenate(tables), axis=0, return_inverse=True)
    offsets = np.split(idx.ravel(), np.cumsum(list(map(len, tables)))[:-1])
    for key, table, ix in zip(groups, tables, offsets, strict=True):
        np.testing.assert_array_equal(unique[ix], table)
        indices[key + "_index"] = ix
    return {"x": unique, **indices}


def batch_key(items):
    return np.array(
        [hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest() for t in items]
    )


def run(checkpoint, only_check=False):
    batch, locks = training()
    data = inputs()
    if PATH.exists():
        with np.load(PATH) as f:
            assert set(f.files) == set(data)
            for k, x in data.items():
                np.testing.assert_array_equal(x, f[k])
    else:
        model.save(PATH, data)
    x = torch.from_numpy(data["x"].reshape(-1, 2, 8))
    hidden = x.clone()
    hidden[:, 1, 4] = 0
    print("training", batch[0].shape, "test", len(x), flush=True)
    if only_check:
        return
    reader = model.net.Reader(checkpoint)
    ordinary = reader.base.net.ordinary()
    assert ordinary.shape == (6, 248320)
    with np.load(fit.base.rank.PATH) as rank:
        np.testing.assert_array_equal(reader.h[False].numpy(), rank["h"])
        assert reader.scale[False] == float(rank["scale"])
        h = rank["h"][3] / rank["scale"]
    for seed in SEEDS:
        dest = output(seed)
        if dest.exists():
            with np.load(dest) as z:
                assert str(z["input"]) == model.sha(PATH) and int(z["seed"]) == seed
                assert (
                    tuple(z["training"]) == tuple(locks)
                    and dest.with_suffix(".json").exists()
                )
                np.testing.assert_array_equal(z["batch"], batch_key(batch))
            continue
        print("start", seed, flush=True)
        times = {"fit": {}, "read": {}}
        with patch.object(fit, "SEED", seed):
            order = fit.order()
            np.testing.assert_array_equal(
                order.ravel(), np.random.default_rng(seed).permutation(2560)
            )
            doc = {
                "input": np.array(model.sha(PATH)),
                "training": np.array(locks),
                "batch": batch_key(batch),
                "order": order,
                "seed": np.array(seed),
            }
            for kind in fit.base.FIT:
                start = perf_counter()
                doc["w_" + kind], doc["loss_" + kind] = interval.optimize(
                    reader, batch, kind
                )
                times["fit"][kind] = perf_counter() - start
        fit.base.predict(reader, doc, x, times)
        assert doc["audit"].max() < 1e-8 and not doc["relationOff"].any()
        study.prior.cause.checks.validate_readers(
            {**doc, **{"test_" + k: doc[k] for k in NAMES}}, "test", data["x"], h
        )
        with torch.no_grad():
            w = torch.from_numpy(doc["w_internal"])
            doc["hiddenAudit"] = model.audit(reader, hidden[:: len(x) // 16], w)
            assert doc["hiddenAudit"].max() < 1e-8
            start = perf_counter()
            doc["hidden"] = torch.cat(
                [model.read(reader, b, w, "internal") for b in hidden.split(256)]
            ).numpy()
            times["read"]["hidden"] = perf_counter() - start
        assert np.isfinite(doc["hidden"]).all() and torch.equal(
            ordinary, reader.base.net.ordinary()
        )
        doc["ordinary"] = np.array([6, 0])
        model.save(dest, doc)
        with dest.with_suffix(".json").open("x") as f:
            print(json.dumps(times, indent=2, sort_keys=True, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), sys.argv[2:] == ["--check"])
