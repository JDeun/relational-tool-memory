"""R2030. Approximate the frozen Qwen readout without changing its learned writes."""

import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_reliability_residual as train
import torch

model = train.model
LOCK = "3ee8c64c8c36ea4eaaf19aace9744b0a1e1fe9d30ea513977770ca66ef21b7b2"
PATH = train.PATH.with_name("rtm-autoresearch-2030-reliability-collapse.npz")
TIMES = PATH.with_name("rtm-autoresearch-2030-times.json")


def bilinear(x, c):
    return ((x[:, 0] @ c) * x[:, 1]).sum(-1)


def distill(x, target, mass):
    u = np.einsum("bi,bj->bij", x[:, 0], x[:, 1]).reshape(len(x), 64)
    assert (mass > 0).all()
    scale = np.sqrt(mass)
    c, _, rank, singular = np.linalg.lstsq(
        u * scale[:, None], target * scale, rcond=1e-10
    )
    np.testing.assert_allclose(u @ c, bilinear(x, c.reshape(8, 8)), rtol=0, atol=1e-10)
    return c.reshape(8, 8), rank, singular


@torch.no_grad()
def prepare(path):
    assert model.source.sha(train.PATH) == LOCK
    with np.load(train.PATH, allow_pickle=False) as f:
        w = torch.from_numpy(f["internal_weights"])
        d = float(f["divisors"][0])
        saved = f["scores"][0]
    batch, held, _, weight, _ = model.inputs()
    x = batch[0][batch[-1]]
    mass = weight[None, :, None].expand_as(batch[-1])[batch[-1]]
    u, state, keep, valid = held
    rows = u[valid]
    times = {}
    t = perf_counter()
    with torch.enable_grad():
        reader = model.prior.study.net.Reader(path)
    times["setup"] = perf_counter() - t

    def read(v):
        return (
            torch.cat([model.read(reader, z, "internal", w) for z in v.split(256)]) / d
        )

    t = perf_counter()
    target = read(x)
    times["teacher"] = perf_counter() - t
    t = perf_counter()
    c, rank, sv = distill(x.numpy(), target.numpy(), mass.numpy())
    times["distill"] = perf_counter() - t
    q = w[0] @ reader.h[False][0] @ w[1].T / (reader.scale[False] * d)
    mix = model.read(reader, rows, "mixed", w) / d
    torch.testing.assert_close(mix, bilinear(rows, q), rtol=0, atol=1e-11)
    t = perf_counter()
    restored = read(rows)
    times["internal"] = perf_counter() - t
    err = (restored - torch.from_numpy(saved)[valid]).abs().max().item()
    assert err < 1e-10
    scores = torch.zeros((2, *keep.shape), dtype=keep.dtype)
    coefs = torch.stack([q, torch.from_numpy(c)])
    for i, k in enumerate(("mixed", "distilled")):
        t = perf_counter()
        s = bilinear(rows, coefs[i])
        times[k] = perf_counter() - t
        scores[i, valid] = s
    forecast = train.direct.project(state, scores, keep)
    return {
        "scores": scores.numpy(),
        "forecast": forecast.numpy(),
        "coefficients": coefs.numpy(),
        "source": np.array(LOCK),
        "teacher": target.numpy(),
        "rank": np.array(rank),
        "singular": sv,
        "error": np.array(err),
    }, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(model.base, "PROMPT", model.prompt.PROMPT),
        patch.object(model.base, "WORDS", model.prompt.WORDS),
        patch.object(model.base, "IDS", model.prompt.IDS),
    ):
        doc, times = prepare(Path(sys.argv[1]))
    model.source.data.data.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    print(doc["rank"], doc["error"], times)
