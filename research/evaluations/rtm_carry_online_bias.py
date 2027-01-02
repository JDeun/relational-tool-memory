"""R2095–2096. Separate an average recovery tendency from experience-specific scores."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_scale as scale
import torch

model = scale.model
PATH = scale.PATH.with_name("rtm-autoresearch-2095-train-read.npz")
FROZEN = PATH.with_name("rtm-autoresearch-2096-bias.npz")
BASE = scale.transfer.BASE
LOCK = scale.transfer.INPUT
FITS = ("constant", "ordinal", "linear")
NAMES = ("internal", "off", "mean", "meanOrdinal", "centered", *FITS)
MAIN = ("meanOrdinal", "ordinal", "linear")
WEIGHT = torch.from_numpy(model.inputs.old.data.WEIGHT)


def means(scores):
    # Equal weight for each history, then each check within a history.
    series = (scores * WEIGHT[None, :, None]).sum(1).mean(0)
    return series.mean(), series


def train_read(path):
    model_endpoint = scale.transfer
    assert model.sha(model.WEIGHTS) == model_endpoint.WEIGHTS
    (x, *_), _ = model.load(LOCK)
    rows = x.reshape(-1, 2, 8)
    reader = model.net.Reader(path)
    with np.load(model.WEIGHTS) as f:
        w = torch.from_numpy(f["internal"])
        assert str(f["prompt"]) == model.net.base.PROMPT
        assert float(f["scale"]) == reader.scale[False]
    check = model.audit(reader, rows[::576], w)
    with torch.no_grad():
        s = torch.cat(
            [model.read(reader, b, w, "internal") for b in rows.split(256)]
        ).reshape(128, 9, 8)
    assert torch.isfinite(s).all()
    return {
        "source": np.array(LOCK),
        "weights": np.array(model_endpoint.WEIGHTS),
        "scores": s.numpy(),
        "checks": check,
    }


def read(x, k, w):
    if k == "linear":
        return x.flatten(-2) @ w
    if k not in ("constant", "ordinal"):
        raise ValueError("invalid control")
    return w.expand(x.shape[:-2])


def fit(batch, y, k):
    x, m, h, p, t = batch
    size = {"constant": 1, "ordinal": 8, "linear": 16}[k]
    w = torch.zeros(size, dtype=p.dtype, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    for i in model.order().tolist():
        opt.zero_grad(set_to_none=True)
        s = read(x[i], k, w)
        q = model.project(s, m[i], h[i], p[i], t[i])
        loss = ((q - y[i]).square().mean(1) * WEIGHT).sum()
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(loss.item())
    return w.detach(), np.array(losses)


def predict(doc, held):
    x, m, h, p, t = held
    assert model.sha(model.PATH) == BASE and model.sha(PATH) == str(doc["training"])
    with np.load(model.PATH) as f:
        score = torch.from_numpy(f["scores"][0])
        ref = f["forecast"]
    with np.load(PATH) as f:
        assert str(f["source"]) == LOCK and str(f["weights"]) == scale.transfer.WEIGHTS
        avg, sequence = means(torch.from_numpy(f["scores"]))
    scores = [
        score,
        torch.zeros_like(score),
        avg.expand_as(score),
        sequence.expand_as(score),
        score - sequence,
    ]
    scores.extend(read(x, k, torch.from_numpy(doc[k])) for k in FITS)
    pred = torch.stack([model.project(s, m, h, p, t) for s in scores]).numpy()
    np.testing.assert_allclose(pred[:2], ref[[0, 7]], atol=1e-12, rtol=0)
    assert np.isfinite(pred).all() and -1e-12 <= pred.min() <= pred.max() <= 1 + 1e-12
    return pred, sequence.numpy()


def prepare(lock):
    assert model.sha(PATH) == lock
    batch, held = model.load(LOCK)
    data, _ = model.inputs.training.receipts.prior.data.timing.read()
    y = torch.from_numpy(
        np.array([r["y"] for r in data["sets"][:4]], float).reshape(128, 64)
    )
    doc = {"training": np.array(lock), "held": np.array(BASE), "names": np.array(NAMES)}
    for k in FITS:
        w, loss = fit(batch, y, k)
        doc[k] = w.numpy()
        doc[k + "_loss"] = loss
    doc["forecast"], doc["means"] = predict(doc, held)
    return doc


if __name__ == "__main__":
    torch.set_num_threads(4)
    model.save(PATH, train_read(Path(sys.argv[1])))
    torch.set_num_threads(1)
    model.save(FROZEN, prepare(model.sha(PATH)))
