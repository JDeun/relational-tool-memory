"""R2127. Query-time joint RTM and two direct readers on the same inputs."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_inputs as inputs
import torch

model = inputs.model
LOCK = "e5c6ca50610bd541a662f19a9ed4ab05bee6359382e9e2cbc84e16d4f89ba38c"
TRAIN = "73e42be0cfade2c7e2241304c454ecdba9825c09ea9e9921b62a9d2e46e27f23"
PATH = inputs.PATH.with_name("rtm-autoresearch-2127-current.npz")
WEIGHTS = PATH.with_name("rtm-autoresearch-2127-current-weights.npz")
TIMES = PATH.with_name("rtm-autoresearch-2127-times.json")
FIT = ("internal", "direct", "mlp")
NAMES = (*FIT, "relationOff")


def load():
    assert model.sha(inputs.PATH) == LOCK
    doc = inputs.prepare(TRAIN)
    with np.load(inputs.PATH) as f:
        assert set(doc) == set(f.files)
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    result = []
    with np.load(model.inputs.PATH) as f:
        for prefix, path in (
            ("", inputs.train.PATH),
            ("test_", inputs.train.trace.PATH),
        ):
            with np.load(path) as g:
                v = g["values"]
            on = np.arange(64) >= f[prefix + "steps"][:, None, :1]
            x = doc[prefix + "x"]
            np.testing.assert_array_equal(
                x[..., 0, 0], np.broadcast_to(on, x.shape[:3])
            )
            result.append(
                tuple(
                    torch.from_numpy(a)
                    for a in (x, v[..., 0], v[..., 1], f[prefix + "keep"], on)
                )
            )
    return result


def project(s, m, h, p, on):
    shift = torch.expm1(torch.where(on, s, 0.0).tanh())
    return (p + shift * h) / (1 + shift * m)


def fit(reader, batch, y, kind):
    x, m, h, p, on = batch
    w = model.policy.policy.initial(kind).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    weight = torch.from_numpy(model.inputs.old.data.WEIGHT)
    losses = []
    for step, i in enumerate(model.order().tolist(), 1):
        opt.zero_grad(set_to_none=True)
        s = model.read(reader, x[i].flatten(0, 1), w, kind).reshape(9, 64)
        q = project(s, m[i], h[i], p[i], on[i])
        loss = ((q - y[i]).square().mean(1) * weight).sum()
        loss.backward()
        assert torch.isfinite(w.grad).all()
        opt.step()
        losses.append(loss.item())
        if step % 64 == 0:
            print(kind, step, losses[-1], flush=True)
    return w.detach().numpy(), np.asarray(losses)


def training_targets():
    data, _ = model.inputs.training.receipts.prior.data.timing.read()
    return torch.from_numpy(
        np.array([r["y"] for r in data["sets"][:4]], float).reshape(128, 64)
    )


@torch.no_grad()
def predict(reader, batch, weights, times):
    x, m, h, p, on = batch
    rows = x.reshape(-1, 2, 8)
    active = rows[rows[:, 0, 0] > 0]
    probe = active[torch.linspace(0, len(active) - 1, 16).long()]
    checks = model.audit(reader, probe, torch.from_numpy(weights["internal"]))
    qs = []
    scores = []
    for k in NAMES:
        w = torch.from_numpy(weights["internal" if k == "relationOff" else k])
        start = perf_counter()
        s = torch.cat([model.read(reader, b, w, k) for b in rows.split(256)]).reshape(
            p.shape
        )
        q = project(s, m, h, p, on)
        times["read"][k] = perf_counter() - start
        print("read", k, times["read"][k], flush=True)
        assert torch.equal(q.masked_select(~on), p.masked_select(~on))
        scores.append(s)
        qs.append(q)
    torch.testing.assert_close(qs[-1], p, rtol=0, atol=1e-12)
    q = torch.stack(qs)
    assert q.min() >= -1e-12 and q.max() <= 1 + 1e-12
    return {
        "forecast": q.numpy(),
        "scores": torch.stack(scores).numpy(),
        "names": np.array(NAMES),
        "weights": np.array(model.sha(WEIGHTS)),
        "source": np.array(LOCK),
        "checks": checks,
    }


def main(checkpoint):
    batch, held = load()
    y = training_targets()
    start = perf_counter()
    reader = model.net.Reader(checkpoint)
    before = reader.base.net.ordinary()
    times = {"setup": perf_counter() - start, "train": {}, "read": {}}
    print("ready", times["setup"], flush=True)
    weights = {
        "schedule": model.order().numpy(),
        "names": np.array(FIT),
        "source": np.array(LOCK),
        "prompt": np.array(model.net.base.PROMPT),
        "ids": np.array(model.net.base.IDS),
        "scale": np.array(reader.scale[False]),
    }
    for k in FIT:
        start = perf_counter()
        weights[k], weights[k + "_loss"] = fit(reader, batch, y, k)
        times["train"][k] = perf_counter() - start
    model.save(WEIGHTS, weights)
    doc = predict(reader, held, weights, times)
    after = reader.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    doc["ordinary"] = np.array([len(before), int((before != after).sum())])
    model.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(Path(sys.argv[1]))
