"""R1603. Train paired direct controls on sixteen independent block orders."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_permutation as trial
import torch

train, study = trial.train, trial.study
PATH = trial.score.prior.root / "rtm-autoresearch-1603-order.npz"
NAMES = trial.NAMES[:3]


def orders():
    rng = np.random.default_rng(160301)
    order = np.stack([rng.permutation(128) for _ in range(16)])
    assert np.unique(order, axis=0).shape == (16, 128)
    assert (np.sort(order, axis=1) == np.arange(128)).all()
    return order


def prepare(folder):
    data, x = study.timing.read()
    table, idx, a = train.load(study.blocks.PATH, "cpu")
    rows = data["sets"][:4]
    prev, now = train.fit.base.inputs(rows, "cpu")
    mass = torch.tensor([r["x"] for r in rows], dtype=torch.float64).reshape(-1, 3, 2)
    scales = torch.from_numpy(
        trial.schedule(train.condition(mass)[1][idx].numpy())[0][:3]
    )
    fn = study.blocks.direct.replay.direct.full.score.base.bilinear
    held = train.fit.base.inputs(data["sets"][4:], "cpu")
    matrices, losses, signals = [], [], {}
    seq = orders()
    for j, order in enumerate(torch.from_numpy(seq)):
        batches = []
        for pair in order.split(2):
            steps = idx[pair].flatten()
            vectors = train.fit.base.rotate(prev[steps], now[steps])
            batches.append((*vectors, table[pair], a[pair]))
        for name, scale in zip(NAMES, scales[:, order], strict=True):
            w, loss = trial.optimize(fn, batches, scale)
            if name in ("weighted", "detection"):
                wt, ls = train.train(
                    rows, fn, "cpu", (table[order], idx[order], a[order]), name
                )
                assert torch.equal(w, wt) and ls == loss
            matrices.append(w.numpy())
            losses.append(loss)
            signals[j, name] = train.fit.base.predict(fn, *held, w)[1].numpy()
    print("verified 32 paired fits", flush=True)
    pred = study.forecast(folder, data, x, signals)
    outputs = np.array([[pred[j, name]["tool"] for name in NAMES] for j in range(16)])
    assert outputs.shape == (16, 3, 3, 128, 64)
    return {
        "names": np.array(NAMES),
        "orders": seq,
        "predictions": outputs,
        "matrices": np.stack(matrices).reshape(16, 3, 8, 8),
        "losses": np.array(losses).reshape(16, 3, 64),
        "inputs": np.array(study.timing.TRAIN),
        "blocks": np.array(train.BLOCKS),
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
    print(trial.b.decoder.sha256_file(PATH))
