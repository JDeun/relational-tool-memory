"""R2152–2153. Learn whether the current verification is worth spending."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_utility as data
import torch

model = data.model
FIT = ("internal", "direct", "mlp", "constant")
NAMES = (*FIT, "relationOff")
PATH = data.PATH.with_name("rtm-autoresearch-2153-stopping.npz")
WEIGHTS = PATH.with_name("rtm-autoresearch-2152-stopping-weights.npz")
TIME = PATH.with_name("rtm-autoresearch-2153-stopping-times.json")


def load(lock):
    assert model.sha(data.PATH) == lock
    with np.load(data.PATH) as f:
        doc = {k: f[k] for k in f.files}
    data.validate(doc)
    return tuple(torch.from_numpy(doc[k]) for k in ("x", "test_x", "reward")) + (
        float(doc["cut"]),
    )


def logits(x, score, cut, error_anchor=False):
    value = x[..., 0, 5] if error_anchor else x[..., 1, 7]
    return torch.log((value + 1e-5) / (cut + 1e-5)) + 2 * score.tanh()


def expected(z, reward):
    p = (2 * z).sigmoid()
    reach = torch.cat((torch.ones_like(p[..., :1]), 1 - p[..., :-1]), dim=-1).cumprod(
        -1
    )
    return (p * reach * reward).sum(-1)


def choose(z):
    hits = z >= 0
    return torch.where(hits.any(-1), hits.long().argmax(-1), -1)


def scores(reader, x, k, w):
    if k == "constant":
        return w.expand(x.shape[:-2])
    return model.read(reader, x.reshape(-1, 2, 8), w, k).reshape(x.shape[:-2])


def fit(reader, x, r, cut, k, error_anchor=False):
    init = (
        torch.zeros(1, dtype=x.dtype)
        if k == "constant"
        else model.policy.policy.initial(k)
    )
    w = init.requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    weights = torch.from_numpy(data.trial.select.WEIGHT)
    losses = []
    for i in model.order().tolist():
        opt.zero_grad(set_to_none=True)
        z = logits(x[i], scores(reader, x[i], k, w), cut, error_anchor)
        loss = -(weights @ expected(z, r[i]))
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(loss.item())
    return w.detach().numpy(), np.array(losses)


@torch.no_grad()
def predict(reader, x, w, times, cut, weights_path=WEIGHTS, error_anchor=False):
    rows = x.reshape(-1, 2, 8)
    probe = rows[torch.linspace(0, len(rows) - 1, 16).long()]
    checks = model.audit(reader, probe, torch.from_numpy(w["internal"]))
    values = []
    for k in NAMES:
        a = torch.from_numpy(w["internal" if k == "relationOff" else k])
        start = perf_counter()
        s = torch.cat([scores(reader, b, k, a) for b in rows.split(256)]).reshape(
            x.shape[:-2]
        )
        times["read"][k] = perf_counter() - start
        print("read", k, times["read"][k], flush=True)
        values.append(s)
    raw = torch.stack(values)
    assert raw[-1].abs().max() < 1e-10 and raw.isfinite().all()
    # Use the exact null contribution to avoid tipping equality at the cut.
    raw[-1] = 0
    choices = choose(logits(x, raw, cut, error_anchor)).numpy()
    with np.load(data.trial.select.PATH) as f:
        np.testing.assert_array_equal(
            choices[-1], f["choices"][4 if error_anchor else 3]
        )
    return {
        "source": w["source"],
        "weights": np.array(model.sha(weights_path)),
        "names": np.array(NAMES),
        "checks": checks,
        "scores": raw.numpy(),
        "choices": choices,
    }


def main(
    path,
    lock,
    *,
    loader=load,
    weights_path=WEIGHTS,
    output=PATH,
    timing=TIME,
    error_anchor=False,
):
    x, test, reward, cut = loader(lock)
    start = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    times = {"setup": perf_counter() - start, "train": {}, "read": {}}
    weights = {
        "source": np.array(lock),
        "names": np.array(FIT),
        "schedule": model.order().numpy(),
        "cut": np.array(cut),
        "prompt": np.array(model.net.base.PROMPT),
        "ids": np.array(model.net.base.IDS),
        "scale": np.array(reader.scale[False]),
    }
    for k in FIT:
        start = perf_counter()
        weights[k], weights[k + "_loss"] = fit(reader, x, reward, cut, k, error_anchor)
        times["train"][k] = perf_counter() - start
        print("train", k, times["train"][k], flush=True)
    model.save(weights_path, weights)
    doc = predict(reader, test, weights, times, cut, weights_path, error_anchor)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 0])
    model.save(output, doc)
    if not timing.exists():
        with timing.open("x") as f:
            print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(Path(sys.argv[1]), sys.argv[2])
