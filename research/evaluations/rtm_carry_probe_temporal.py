"""R1882. Write a past confirmation and its present evidence separately into Qwen."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_probe_temporal_data as train
import rtm_trust_cause_interaction as net
import torch

source = train.source
sha = source.prev.b.decoder.sha256_file
TRAIN = "bd5830fac9d058d2171f6ab5e8f605465f125b4bbe55341ef92a843ddaca1968"
HELD = "1e1d4769fac778e6eac3fa9c80d979cd0b898a6294ca4c532c37fec1fd38c60e"
PATH = train.PATH.with_name("rtm-autoresearch-1882-temporal.npz")
TIMES = train.PATH.with_name("rtm-autoresearch-1882-times.json")
KINDS = ("internal", "direct", "mixed", "rotate", "permuted")


def encode(raw, m, u, lag):
    # No gold state, tool outcome or indicator of which delivery was flipped.
    r, t = np.where(lag > 0)
    s = t - lag[r, t]
    assert (s >= 0).all() and (lag[r, s] == 0).all()
    past = raw[:, r, s] - m[r, s]
    weight = u[:, r, s]
    relation = np.broadcast_to(m[r, t], past.shape)
    x = np.concatenate(
        [
            past.reshape(2, len(r), 6),
            weight[..., None],
            past[..., 1].sum(-1, keepdims=True),
        ],
        -1,
    )
    log = np.log(u[:, r, t]) - np.log(weight)
    y = np.concatenate(
        [
            relation.reshape(2, len(r), 6),
            log[..., None],
            np.broadcast_to(lag[r, t] / 64, log.shape)[..., None],
        ],
        -1,
    )
    current = raw[:, r, t]
    updated = current + (0.1 / (0.1 + 0.8 * u[:, r, t]))[..., None, None] * (
        relation - current
    )
    np.testing.assert_allclose(updated.sum((-1, -2)), 1.0, atol=1e-11, rtol=0)
    return torch.from_numpy(np.stack([x, y], -2)), torch.from_numpy(updated)


def training(path=train.PATH, lock=TRAIN, source_key=train.timing.TRAIN):
    assert sha(path) == lock
    data, _ = train.timing.read()
    with np.load(path, allow_pickle=False) as f:
        assert str(f["source"]) == source_key
        lag = f["lag"]
        x, b = encode(f["raw"], f["m"], f["u"], lag)
    y = np.asarray([v["y"] for v in data["sets"][:4]], dtype=float).reshape(128, 64)[
        lag > 0
    ]
    assert np.isin(y, [0, 1]).all() and len(y) == 5273
    return x, b, torch.from_numpy(y)


def held():
    assert sha(source.PATH) == HELD
    _, lag, a, _, m = source.earlier.distributions()
    with np.load(source.earlier.score.study.PATH, allow_pickle=False) as f:
        u = f["u"]
    x, b = encode(a, m, u, lag.reshape(384, 64))
    with np.load(source.PATH, allow_pickle=False) as f:
        np.testing.assert_array_equal(lag, f["lag"])
        p = f["p"][:, 0].reshape(2, 3, 128, 64)
        np.testing.assert_allclose(b[..., 1].sum(-1), p[:, lag > 0], atol=1e-11, rtol=0)
    return x, b, lag


def write(x, w):
    return torch.stack([x[:, i] @ w[i] for i in (0, 1)], -1)


def predict(b, s):
    # End state is included in the normal row in the R1635 representation.
    y = b * (0.8 * s[..., :3].tanh()).exp().unsqueeze(-1)
    return y[..., 1].sum(-1) / y.sum((-2, -1))


def fit(reader, kind, inputs, schedule, sample_weight=None, *, contextual=False):
    x, b, y = inputs
    w = net.initial().requires_grad_()
    optimizer = torch.optim.Adam([w], lr=0.01)
    loss = []
    for idx in schedule:
        optimizer.zero_grad(set_to_none=True)
        z = write(x[:, idx].reshape(-1, 2, 8), w)
        if contextual:
            score = reader.context_score(z, kind, x[:, idx].reshape(-1, 2, 8))
        else:
            score = reader.score(z, kind)
        score = score.reshape(2, -1, 4)
        p = predict(b[:, idx], score)
        losses = (p - y[idx]).square()
        if sample_weight is not None:
            losses = losses * sample_weight[:, idx]
        err = losses.mean(1)
        value = 0.9 * err[0] + 0.1 * err[1]
        value.backward()
        assert torch.isfinite(w.grad).all()
        optimizer.step()
        loss.append(value.item())
    return w.detach(), loss


@torch.no_grad()
def check(reader, x, b, w):
    z = write(x, w)
    inputs = net.corners(z)
    raw = reader.full(inputs)
    diff = (raw - reader.logits(inputs)).abs().max()
    score = reader.score(z, "internal")
    pred = predict(b, score)
    ref = predict(b, net.joint(raw) / reader.scale[False])
    checks = {"full": float(diff), "forecast": float((pred - ref).abs().max())}
    for name, mask in (("experience", [0, 1]), ("relation", [1, 0]), ("both", [0, 0])):
        off = reader.score(z * z.new_tensor(mask), "internal")
        checks[name] = float((predict(b, off) - b[..., 1].sum(-1)).abs().max())
    checks["restore"] = float(
        (predict(b, reader.score(write(x, w), "internal")) - pred).abs().max()
    )
    assert max(checks.values()) < 1e-8, checks
    return checks


def prepare(
    path,
    *,
    training_data=(train.PATH, TRAIN, train.timing.TRAIN),
    transform=None,
    weight_fn=None,
):
    inputs = training(*training_data)
    sample_weight = weight_fn(inputs[1]) if weight_fn is not None else None
    x, b, lag = held()
    if transform is not None:
        inputs = (transform(inputs[0]), *inputs[1:])
        x = transform(x)
    start = perf_counter()
    reader = net.Reader(path)
    before = reader.base.net.ordinary()
    times = {"load": perf_counter() - start, "train": {}, "read": {}}
    rng = torch.Generator().manual_seed(188201)
    schedule = torch.randint(len(inputs[-1]), (64, 128), generator=rng)
    predictions = []
    weights = []
    losses = []
    for k in KINDS:
        start = perf_counter()
        w, loss = fit(reader, k, inputs, schedule, sample_weight)
        times["train"][k] = perf_counter() - start
        weights.append(w.numpy())
        losses.append(loss)
        with torch.no_grad():
            a = x.reshape(-1, 2, 8)
            c = b.reshape(-1, 3, 2)
            start = perf_counter()
            s = torch.cat([reader.score(write(row, w), k) for row in a.split(256)])
            p = predict(c, s).reshape(2, -1)
            times["read"][k] = perf_counter() - start
            assert p.shape == (2, 15746) and 0 <= p.min() <= p.max() <= 1
            predictions.append(p.numpy())
            if k == "internal":
                checks = check(reader, a[::2000], c[::2000], w)
        print(k, times["train"][k], times["read"][k], flush=True)
    after = reader.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    assert all(v.grad is None for v in reader.base.net.model.parameters())
    return {
        **(
            {"sample_weight": sample_weight.numpy()}
            if sample_weight is not None
            else {}
        ),
        "source": np.array(training_data[1]),
        "held": np.array(HELD),
        "names": np.array(KINDS),
        "weights": np.stack(weights),
        "loss": np.array(losses),
        "predictions": np.stack(predictions),
        "lag": lag,
        "checks": np.array(list(checks.values())),
        "checkNames": np.array(list(checks)),
        "ordinary": np.array([len(before), 0]),
        "schedule": schedule.numpy(),
    }, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(sha(PATH), doc["checks"])
