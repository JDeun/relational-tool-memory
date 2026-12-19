"""R1605. Project the proposed Adam displacement using training activity only."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_order as order
import rtm_carry_order_score as parent
import torch

study, train, b = order.study, order.train, order.trial.b
PATH = order.trial.score.prior.root / "rtm-autoresearch-1605-guard.npz"
NAMES = ("active", "random")


def project(h, g):
    h, g = h.double(), g.double()
    dot = (h * g).sum()
    if dot <= 0:
        return h, False
    return h - g * (dot / g.square().sum()), True


def masks(a, seed):
    truth = a.reshape(64, 32).bool()
    rng = np.random.default_rng(seed)
    sham = torch.from_numpy(rng.permuted(truth.numpy(), axis=1))
    assert torch.equal(sham.sum(1), truth.sum(1))
    return torch.stack((truth, sham)).reshape(2, 64, 2, 16)


def learn(fn, batches, selection):
    w = torch.zeros(8, 8, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    steps = []
    for (m, delta, tab, a, z), mask in zip(batches, selection, strict=True):
        opt.zero_grad(set_to_none=True)
        q = train.fit.intervals(fn(m, delta, w).reshape(2, 16, 3), tab)
        error = (q - a).square()
        main = (z * (q - a)).square().mean()
        if mask.any():
            protect = error[mask].mean()
            (g,) = torch.autograd.grad(protect, w, retain_graph=True)
        else:
            protect = torch.tensor(0.0)
            g = torch.zeros_like(w)
        main.backward()
        assert g.isfinite().all() and w.grad.isfinite().all()
        before = w.detach().clone()
        opt.step()
        with torch.no_grad():
            move = w.double() - before.double()
            step, changed = project(move, g)
            if changed:
                w.copy_(before.double() + step)
            assert (step * g.double()).sum() <= 1e-14
            actual = float(((w.double() - before.double()) * g.double()).sum())
            if mask.any():
                after = train.fit.intervals(fn(m, delta, w).reshape(2, 16, 3), tab)
                updated = (after - a).square()[mask].mean()
            else:
                updated = protect
            steps.append(
                [
                    float(main),
                    int(mask.sum()),
                    int(changed),
                    float(protect),
                    float(updated),
                    float((move * g).sum()),
                    actual,
                ]
            )
    assert len(steps) == 64 and w.isfinite().all() and w.norm() > 0
    return w.detach(), steps


def prepare(folder):
    assert b.decoder.sha256_file(order.PATH) == parent.LOCK
    with np.load(order.PATH, allow_pickle=False) as doc:
        seq = doc["orders"]
        np.testing.assert_array_equal(seq, order.orders())
        original = doc["matrices"][:, 0]
    data, x = study.timing.read()
    table, idx, a = train.load(study.blocks.PATH, "cpu")
    rows = data["sets"][:4]
    prev, now = train.fit.base.inputs(rows, "cpu")
    mass = torch.tensor([r["x"] for r in rows], dtype=torch.float64).reshape(-1, 3, 2)
    scale = train.condition(mass)[1][idx]
    fn = study.blocks.direct.replay.direct.full.score.base.bilinear
    held = train.fit.base.inputs(data["sets"][4:], "cpu")
    matrices, stats, signals, all_masks = [], [], {}, []
    for j, ids in enumerate(torch.from_numpy(seq)):
        batches = []
        for pair in ids.split(2):
            steps = idx[pair].flatten()
            vectors = train.fit.base.rotate(prev[steps], now[steps])
            batches.append((*vectors, table[pair], a[pair], scale[pair]))
        groups = masks(a[ids], 160501 + j)
        all_masks.append(groups.numpy())
        ref, _ = learn(fn, batches, torch.zeros_like(groups[0]))
        np.testing.assert_array_equal(ref.numpy(), original[j])
        for name, selection in zip(NAMES, groups, strict=True):
            w, steps = learn(fn, batches, selection)
            matrices.append(w.numpy())
            stats.append(steps)
            signals[j, name] = train.fit.base.predict(fn, *held, w)[1].numpy()
    print("verified all 16 unprotected controls", flush=True)
    pred = study.forecast(folder, data, x, signals)
    outputs = np.array([[pred[j, name]["tool"] for name in NAMES] for j in range(16)])
    assert outputs.shape == (16, 2, 3, 128, 64)
    return {
        "names": np.array(NAMES),
        "orders": seq,
        "masks": np.stack(all_masks),
        "predictions": outputs,
        "matrices": np.stack(matrices).reshape(16, 2, 8, 8),
        "steps": np.asarray(stats).reshape(16, 2, 64, 7),
        "parent": np.array(parent.LOCK),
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
