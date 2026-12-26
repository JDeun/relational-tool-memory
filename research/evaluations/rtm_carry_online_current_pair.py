"""R2140–2141. Center a recovery write on both possible current observations."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_twins as twin
import torch

base = twin.prior.trial
model = twin.model
PATH = twin.PATH.with_name("rtm-autoresearch-2141-pair.npz")
WEIGHTS = PATH.with_name("rtm-autoresearch-2141-pair-weights.npz")
TIMES = PATH.with_name("rtm-autoresearch-2141-times.json")


def load(lock):
    assert model.sha(twin.PATH) == lock
    current = base.load()
    batches = []
    with np.load(twin.PATH) as f, np.load(twin.timeline.PATH) as g:
        assert str(f["source"]) == model.sha(twin.timeline.PATH)
        for key, (_, m, h, p, _) in zip(("", "test_"), current, strict=True):
            a, b = g[key + "x"], f[key + "other"]
            step = g[key + "steps"]
            count = (step[:, :, None] <= np.arange(64)).sum(1)
            prob = f[key + "q"]
            assert np.isfinite(b).all() and 0 < prob.min() <= prob.max() < 1
            np.testing.assert_array_equal(a[..., 0, 1], -b[..., 0, 1])
            batches.append(
                (
                    torch.from_numpy(np.stack([a, b], axis=3)),
                    torch.from_numpy(prob),
                    torch.from_numpy(count[:, None, :]),
                    m,
                    h,
                    p,
                )
            )
    return batches


def tilt(s, q):
    return q * (s[..., 0] - s[..., 1]).tanh()


def project(s, q, count, m, h, p):
    log = tilt(s, q)
    padded = torch.nn.functional.pad(log, (1, 0))
    z = torch.gather(padded, -1, count.expand_as(p))
    shift = z.expm1()
    return (p + shift * h) / (1 + shift * m)


def fit(reader, batch, y, k):
    w = model.policy.policy.initial(k).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    weight = torch.from_numpy(model.inputs.old.data.WEIGHT)
    loss = []
    for i in model.order().tolist():
        opt.zero_grad(set_to_none=True)
        x, *args = (a[i] for a in batch)
        s = model.read(reader, x.reshape(-1, 2, 8), w, k).reshape(9, 8, 2)
        p = project(s, *args)
        v = ((p - y[i]).square().mean(-1) * weight).sum()
        v.backward()
        assert w.grad.isfinite().all()
        opt.step()
        loss.append(v.item())
    return w.detach().numpy(), np.asarray(loss)


@torch.no_grad()
def predict(reader, batch, w, times):
    x, *args = batch
    rows = x.reshape(-1, 2, 8)
    probe = rows[torch.linspace(0, len(rows) - 1, 16).long()]
    checks = model.audit(reader, probe, torch.from_numpy(w["internal"]))
    scores = []
    forecasts = []
    for k in base.NAMES:
        a = torch.from_numpy(w["internal" if k == "relationOff" else k])
        start = perf_counter()
        s = torch.cat([model.read(reader, r, a, k) for r in rows.split(256)]).reshape(
            *x.shape[:4]
        )
        out = project(s, *args)
        times["read"][k] = perf_counter() - start
        print(k, "read", times["read"][k], flush=True)
        scores.append(s)
        forecasts.append(out)
    torch.testing.assert_close(forecasts[-1], args[-1], atol=1e-12, rtol=0)
    pred = torch.stack(forecasts)
    assert pred.min() >= -1e-12 and pred.max() <= 1 + 1e-12
    return {
        "source": w["source"],
        "names": np.array(base.NAMES),
        "weights": np.array(model.sha(WEIGHTS)),
        "scores": torch.stack(scores).numpy(),
        "forecast": pred.numpy(),
        "checks": checks,
    }


def main(path, lock):
    batch, held = load(lock)
    y = base.training_targets()
    start = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    times = {"setup": perf_counter() - start, "train": {}, "read": {}}
    print("setup", times["setup"], flush=True)
    weights = {
        "names": np.array(base.FIT),
        "source": np.array(lock),
        "schedule": model.order().numpy(),
        "prompt": np.array(model.net.base.PROMPT),
        "ids": np.array(model.net.base.IDS),
        "scale": np.array(reader.scale[False]),
    }
    for k in base.FIT:
        start = perf_counter()
        weights[k], weights[k + "_loss"] = fit(reader, batch, y, k)
        times["train"][k] = perf_counter() - start
        print(k, "train", times["train"][k], flush=True)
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
    main(Path(sys.argv[1]), sys.argv[2])
