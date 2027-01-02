"""R1601. Shuffle training sensitivity independently inside each fixed block."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_utility_score as score
import torch

study = score.study
b, train = study.b, study.train
PATH = score.prior.root / "rtm-autoresearch-1601-permutation.npz"
SEED = 160101
NAMES = ("weighted", "detection", "uniform", *(f"shuffle_{i:02}" for i in range(31)))


def schedule(d):
    assert d.shape == (128, 16)
    rng = np.random.default_rng(SEED)
    index = rng.permuted(np.broadcast_to(np.arange(16), (31, 128, 16)), axis=-1)
    shuffled = np.take_along_axis(d[None], index, axis=-1)
    uniform = np.broadcast_to(np.sqrt(np.mean(d**2, axis=-1, keepdims=True)), d.shape)
    scales = np.concatenate((d[None], np.ones_like(d[None]), uniform[None], shuffled))
    np.testing.assert_array_equal(
        np.sort(shuffled, axis=-1), np.broadcast_to(np.sort(d, axis=-1), shuffled.shape)
    )
    np.testing.assert_allclose((uniform**2).sum(-1), (d**2).sum(-1), atol=1e-12, rtol=0)
    return scales, index


def optimize(fn, batches, scale):
    w = torch.zeros(8, 8, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.01)
    history = []
    for (m, delta, table, a), z in zip(batches, scale.split(2), strict=True):
        optimizer.zero_grad(set_to_none=True)
        q = train.fit.intervals(fn(m, delta, w).reshape(2, 16, 3), table)
        loss = (z * (q - a)).square().mean()
        loss.backward()
        assert w.grad.isfinite().all()
        optimizer.step()
        history.append(float(loss.detach()))
    assert len(history) == 64 and w.isfinite().all() and w.norm() > 0
    return w.detach(), history


def prepare(folder):
    doc = b.fresh.read(study.PATH)
    assert study.timing.digest(doc) == score.LOCK
    data, x = study.timing.read()
    table, idx, a = train.load(study.blocks.PATH, "cpu")
    rows = data["sets"][:4]
    prev, now = train.fit.base.inputs(rows, "cpu")
    mass = torch.tensor([r["x"] for r in rows], dtype=torch.float64).reshape(-1, 3, 2)
    scales, index = schedule(train.condition(mass)[1][idx].numpy())
    batches = []
    for j in range(0, len(idx), 2):
        steps = idx[j : j + 2].flatten()
        vectors = train.fit.base.rotate(prev[steps], now[steps])
        batches.append((*vectors, table[j : j + 2], a[j : j + 2]))
    fn = study.blocks.direct.replay.direct.full.score.base.bilinear
    prev, now = train.fit.base.inputs(data["sets"][4:], "cpu")
    signals, matrices, losses = {}, [], []
    for name, scale in zip(NAMES, torch.from_numpy(scales), strict=True):
        w, loss = optimize(fn, batches, scale)
        if name in NAMES[:2]:
            ref = doc["training"]["bilinear_" + name]
            assert w.tolist() == ref["matrix"] and loss == ref["loss"]
        matrices.append(w.numpy())
        losses.append(loss)
        signals[name] = train.fit.base.predict(fn, prev, now, w)[1].numpy()
    print("matrices reproduced", flush=True)
    pred = study.forecast(folder, data, x, signals)
    for name in NAMES[:2]:
        np.testing.assert_allclose(
            pred[name]["tool"],
            doc["models"]["bilinear_" + name]["tool"],
            rtol=0,
            atol=1e-12,
        )
    return {
        "predictions": np.array([pred[k]["tool"] for k in NAMES]),
        "permutations": index.astype(np.uint8),
        "matrices": np.stack(matrices),
        "losses": np.asarray(losses),
        "names": np.array(NAMES),
        "parent": np.array(score.LOCK),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    result = prepare(parser.parse_args().folder)
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **result)
    with np.load(PATH, allow_pickle=False) as data:
        for k, v in result.items():
            np.testing.assert_array_equal(data[k], v)
    print(b.decoder.sha256_file(PATH))
