"""R3757-3761. One joint write emits a rate for the current request and one to hold."""

import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_accumulated as previous
import torch

train = previous.train
base = train.base
model = base.model
fit = base.fit
SLOTS = (3, 0)
NAMES = (*base.NAMES, "onlyNow", "onlyHold", "reversed")
old_init = model.policy.policy.initial


def output(seed):
    return (
        train.ROOT / f"rtm-autoresearch-{3757 + train.SEEDS.index(seed)}-two-rates.npz"
    )


def initial(kind):
    w = old_init(kind)
    if kind == "mlp":
        return torch.cat([w, w.new_zeros(8)])
    return w


def read(reader, x, w, kind):
    if kind == "mlp":
        h = (x.flatten(1) @ w[:112].reshape(16, 7) + w[112:119]).tanh()
        return torch.stack((h @ w[119:126] + w[126], h @ w[127:134] + w[134]), -1)
    z = model.write(x, w)
    if kind == "relationOff":
        z = z * z.new_tensor([1, 0])
        kind = "internal"
    return reader.score(z, kind)[:, SLOTS]


def prepare():
    ((x, keep, b, a), locks), doc = train.material()
    with np.load(train.PATH) as f:
        assert set(f.files) == set(doc)
        for key in doc:
            np.testing.assert_array_equal(doc[key], f[key])
    d, _ = fit.inputs()
    starts = []
    for i in range(5):
        with np.load(base.calibration.past.output(i)) as f:
            starts.append(f["cross"][0])
    u = d["arrival"][:5]
    v = d["nextStep"][:5]
    time = np.arange(64)
    right = (v > u)[..., None] & (time >= v[..., None])
    live = time >= u[..., None]
    now = (time == u[..., None]) | (right & (time == v[..., None]))
    assert (now.sum(-1) == 1 + (v > u)).all()
    s = np.where(live[:, None, :, None], np.stack(starts), 0.0)
    q = d["second"][:5]
    target = d["targets"][:5, None, :, None, :]
    weight = d["weight"][:5, :, 0]
    delta = q - s

    def combine(values):
        moments = np.empty((5, 2, 256, 2, 9, 2))
        for j, interval in enumerate((live & ~right, right)):
            for k, which in enumerate((now, ~now)):
                moments[:, :, :, j, :, k] = weight * (
                    values * (interval & which)[:, None, :, None]
                ).sum(-1)
        result = torch.from_numpy(moments.reshape(2560, 2, 9, 2))
        assert not result[~keep].any()
        return result

    dual_b = combine(2 * (target - s) * delta)
    dual_a = combine(delta**2)
    for both, single in ((dual_b, b), (dual_a, a)):
        torch.testing.assert_close(both.sum(-1), single, atol=1e-14, rtol=0)
    # Independently measure a two-rate update by direct Brier on the time axis.
    clock = np.maximum(u[..., None], np.where(time >= v[..., None], v[..., None], -1))
    current = live & (time == clock)
    np.testing.assert_array_equal(now, current)
    rate = np.where(current, 0.31, 0.87)[:, None, :, None]
    direct = weight * ((target - s) ** 2 - (target - (s + rate * delta)) ** 2).sum(-1)
    test = torch.tensor([0.31, 0.87], dtype=torch.float64)
    calc = (dual_b * test - dual_a * test.square()).sum((1, 3))
    np.testing.assert_allclose(
        calc.numpy(), direct.reshape(2560, 9), rtol=0, atol=1e-14
    )
    return (x, keep, dual_b, dual_a), locks, doc


def loss(reader, items, kind, w, group):
    x, keep, b, a = items
    active = keep[group]
    rows = x[group][active].reshape(-1, 2, 8)
    ratio = fit.ratio(read(reader, rows, w, kind)).reshape(-1, 9, 2)
    cost = (a[group][active] * ratio.square() - b[group][active] * ratio).sum() / len(
        group
    )
    return cost, len(rows)


def verify(z, x, h):
    assert z["scores"].shape == (6, len(x), 2) and np.isfinite(z["scores"]).all()
    assert not z["scores"][5].any()
    for i, kind in enumerate(("internal", "direct", "mixed", "mlp", "linearized")):
        w = z["w_" + ("internal" if kind == "linearized" else kind)]
        if kind == "mlp":
            assert w.shape == (135,)
            hidden = np.tanh(x @ w[:112].reshape(16, 7) + w[112:119])
            expected = np.stack(
                [hidden @ w[119:126] + w[126], hidden @ w[127:134] + w[134]], -1
            )
        else:
            np.testing.assert_array_equal(w[1, 0], initial(kind)[1, 0])
            a, b = x[:, :8] @ w[0], x[:, 8:] @ w[1]
            if kind == "internal":
                continue
            if kind == "direct":
                prod = a * b
                raw = prod[:, ::2] - prod[:, 1::2]
                expected = (raw - raw.mean(-1, keepdims=True))[:, SLOTS]
            else:
                expected = np.einsum("bi,kij,bj->bk", a, h, b)[:, SLOTS]
        np.testing.assert_allclose(z["scores"][i], expected, rtol=0, atol=1e-10)


@torch.no_grad()
def predict(reader, x, doc, timing):
    rows = x[:: len(x) // 16]
    w = torch.from_numpy(doc["w_internal"])
    errors = []
    for neutral in (False, True):
        data = rows.clone()
        if neutral:
            data[:, 1] = 0
        z = model.write(data, w)
        corners = model.net.corners(z)
        raw = reader.full(corners)
        cached = reader.logits(corners)
        reference = model.net.joint(raw) / reader.scale[False]
        current = read(reader, data, w, "internal")
        errors.extend(
            [
                (raw - cached).abs().max().item(),
                (reference[:, SLOTS] - current).abs().max().item(),
            ]
        )
        if neutral:
            errors.append(current.abs().max().item())
        for mask in ([0, 1], [1, 0], [0, 0]):
            errors.append(
                reader.score(z * z.new_tensor(mask), "internal").abs().max().item()
            )
    assert max(errors) < 1e-8
    doc["audit"] = np.array(errors)
    outputs = []
    for kind in base.NAMES:
        w = torch.from_numpy(doc["w_" + (kind if kind in fit.base.FIT else "internal")])
        start = perf_counter()
        v = torch.cat(
            [read(reader, b, w, fit.base.rank.route(kind)) for b in x.split(256)]
        )
        timing["read"][kind] = perf_counter() - start
        if kind == "relationOff":
            assert v.abs().max() < 1e-10
            v.zero_()
        outputs.append(v.numpy())
    doc["scores"] = np.stack(outputs)


def run(path):
    batch, locks, features = prepare()
    x = torch.from_numpy(features["x"].reshape(-1, 2, 8))
    print("rows", len(x), batch[2].shape, flush=True)
    if path == "--check":
        with (
            patch.object(previous, "loss", loss),
            patch.object(model.policy.policy, "initial", initial),
        ):
            w, history = previous.optimize(None, batch, "mlp")
        assert w.shape == (135,) and history.shape == (640,)
        print("MLP check", float(history.sum()))
        return
    reader = model.net.Reader(Path(path))
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    with np.load(fit.base.rank.PATH) as f:
        np.testing.assert_array_equal(reader.h[False].numpy(), f["h"])
        assert reader.scale[False] == float(f["scale"])
        h = f["h"] / f["scale"]
    for seed in train.SEEDS:
        dest = output(seed)
        if dest.exists():
            with np.load(dest) as z:
                assert int(z["seed"]) == seed and str(z["input"]) == model.sha(
                    train.PATH
                )
                assert dest.with_suffix(".json").exists()
                np.testing.assert_array_equal(z["batch"], base.batch_key(batch))
                verify(z, features["x"], h)
            continue
        print("start", seed, flush=True)
        timing = {"fit": {}, "read": {}}
        with (
            patch.object(fit, "SEED", seed),
            patch.object(previous, "loss", loss),
            patch.object(model.policy.policy, "initial", initial),
        ):
            order = fit.order()
            np.testing.assert_array_equal(
                order.ravel(), np.random.default_rng(seed).permutation(2560)
            )
            doc = {
                "seed": np.array(seed),
                "batch": base.batch_key(batch),
                "order": order,
                "input": np.array(model.sha(train.PATH)),
                "training": np.array(locks),
                "slots": np.array(SLOTS),
            }
            for kind in fit.base.FIT:
                start = perf_counter()
                doc["w_" + kind], doc["loss_" + kind] = previous.optimize(
                    reader, batch, kind
                )
                timing["fit"][kind] = perf_counter() - start
        predict(reader, x, doc, timing)
        verify(doc, features["x"], h)
        assert torch.equal(before, reader.base.net.ordinary())
        doc["ordinary"] = np.array([6, 0])
        model.save(dest, doc)
        with dest.with_suffix(".json").open("x") as f:
            print(json.dumps(timing, indent=2, sort_keys=True, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(sys.argv[1])
