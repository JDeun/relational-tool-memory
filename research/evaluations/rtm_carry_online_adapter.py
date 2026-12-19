"""R2089–2090. Fit two writes on tool outcomes and compare matched recovery readers."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_delivery_reliability_policy as policy
import rtm_carry_online_timeline as inputs
import torch
from rtm_carry_online_tilt import project

net = policy.prior.study.net
write = policy.prior.study.write
sha = inputs.sha
WEIGHTS = inputs.PATH.with_name("rtm-autoresearch-2089-return-weights.npz")
PATH = inputs.PATH.with_name("rtm-autoresearch-2090-return-forecast.npz")
TIMES = PATH.with_name("rtm-autoresearch-2090-times.json")
FIT = ("internal", "direct", "mixed", "permuted", "mlp")
NAMES = (*FIT, "relationOff", "latest", "restore", "exact")


def order():
    rng = torch.Generator().manual_seed(208901)
    return torch.cat([torch.randperm(128, generator=rng) for _ in range(2)])


def read(reader, x, w, kind):
    if kind == "mlp":
        return policy.policy.read(reader, x, kind, w)
    z = write(x, w)
    if kind == "relationOff":
        z = z * z.new_tensor([1.0, 0.0])
        kind = "internal"
    # Last of the four unchanged answer tokens is " restored".
    return reader.score(z, kind)[:, 3]


def load(lock):
    assert sha(inputs.PATH) == lock
    with np.load(inputs.PATH) as f:
        doc = {k: f[k] for k in f.files}
    inputs.verify(doc)
    keys = ("x", "mass", "hit", "keep", "steps")
    return tuple(
        tuple(torch.from_numpy(doc[prefix + k]) for k in keys)
        for prefix in ("", "test_")
    )


def train(reader, batch, y, schedule, kind):
    x, m, h, p, t = batch
    w = policy.policy.initial(kind).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    weight = torch.from_numpy(inputs.old.data.WEIGHT)
    losses = []
    for i in schedule.tolist():
        opt.zero_grad(set_to_none=True)
        s = read(reader, x[i].flatten(0, 1), w, kind).reshape(9, 8)
        forecast = project(s, m[i], h[i], p[i], t[i])
        loss = ((forecast - y[i]).square().mean(1) * weight).sum()
        loss.backward()
        assert torch.isfinite(w.grad).all()
        opt.step()
        losses.append(loss.item())
    return w.detach(), losses


@torch.no_grad()
def audit(reader, x, w):
    z = write(x, w)
    corners = net.corners(z)
    raw = reader.full(corners)
    cached = reader.logits(corners)
    ref = net.joint(raw)[:, 3] / reader.scale[False]
    internal = read(reader, x, w, "internal")
    checks = [(raw - cached).abs().max(), (ref - internal).abs().max()]
    for mask in ([0, 1], [1, 0], [0, 0]):
        checks.append(
            reader.score(z * z.new_tensor(mask), "internal")[:, 3].abs().max()
        )
    checks.append((read(reader, x, w, "internal") - internal).abs().max())
    checks = torch.stack(checks)
    assert checks.max() < 1e-8
    return checks.numpy()


def save(path, doc):
    if path.exists():
        with np.load(path) as f:
            assert set(doc) == set(f.files)
            for k, v in doc.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **doc)
    print(path.name, sha(path), flush=True)


def fit(reader, batch, lock, times):
    data, _ = inputs.training.receipts.prior.data.timing.read()
    y = torch.from_numpy(
        np.array([r["y"] for r in data["sets"][:4]], float).reshape(128, 64)
    )
    schedule = order()
    doc = {
        "source": np.array(lock),
        "names": np.array(FIT),
        "schedule": schedule.numpy(),
        "prompt": np.array(net.base.PROMPT),
        "ids": np.array(net.base.IDS),
        "scale": np.array(reader.scale[False]),
    }
    for k in FIT:
        start = perf_counter()
        w, loss = train(reader, batch, y, schedule, k)
        times["train"][k] = perf_counter() - start
        print(k, "train", times["train"][k], loss[-1], flush=True)
        doc[k] = w.numpy()
        doc[k + "_loss"] = np.array(loss)
    save(WEIGHTS, doc)
    return doc


@torch.no_grad()
def predict(reader, held, weights, times):
    x, m, h, p, t = held
    rows = x.reshape(-1, 2, 8)
    checks = audit(
        reader, rows[:: len(rows) // 16][:16], torch.from_numpy(weights["internal"])
    )
    predictions = []
    values = []
    for k in (*FIT, "relationOff"):
        w = torch.from_numpy(weights["internal" if k == "relationOff" else k])
        start = perf_counter()
        s = torch.cat([read(reader, b, w, k) for b in rows.split(256)]).reshape(
            384, 9, 8
        )
        q = project(s, m, h, p, t)
        times["read"][k] = perf_counter() - start
        print(k, "read", times["read"][k], flush=True)
        values.append(s)
        predictions.append(q)
    torch.testing.assert_close(predictions[-1], p, rtol=0, atol=1e-12)
    predictions.extend((project(values[0], m, h, p, t, latest=True), p))
    with np.load(inputs.old.PATH) as f:
        predictions.append(torch.from_numpy(f["forecast"][3]))
    a = torch.stack(predictions)
    assert -1e-12 <= a.min() <= a.max() <= 1 + 1e-12
    return {
        "forecast": a.numpy(),
        "scores": torch.stack(values).numpy(),
        "names": np.array(NAMES),
        "weights": np.array(sha(WEIGHTS)),
        "source": weights["source"],
        "checks": checks,
    }


def main(checkpoint, lock):
    batch, held = load(lock)
    start = perf_counter()
    reader = net.Reader(checkpoint)
    before = reader.base.net.ordinary()
    times = {"setup": perf_counter() - start, "train": {}, "read": {}}
    weights = fit(reader, batch, lock, times)
    doc = predict(reader, held, weights, times)
    after = reader.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    doc["ordinary"] = np.array([len(before), int((before != after).sum())])
    save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(Path(sys.argv[1]), sys.argv[2])
