"""R5509–5516. Archive frozen Qwen final hidden reads on paired writes only."""

import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_refresh as refresh
import torch
from qwen35_checkpoint import REVISION

from research.runtime.rtm_wide_interaction import WideInteraction, controls

pred, source = refresh.pred, refresh.source
REG = "079fd3b39d1ffa5238ea72f2471d55b72a432bd0"
SEED = 550901
KINDS = ("hidden", "preMLP", "coefficients", "write")
INPUTS = (
    ("5487-confirmation-rewrite", "5488-confirmation-refresh"),
    ("5499-confirmation-transfer", "5500-confirmation-transfer"),
)
LOCKS = (
    (refresh.LOCK, "b96f890ff582ebe800341985b287a0a430313524bfa9896978e42d07f0b8bcf7"),
    (
        "662bc66b0c9fa98a41bf706a31131264370a5c85cc792002e6097be638fe52a4",
        "3e4cfca6080d7d106cf1e571b8ada876ddeb1649f5f243fc298b635ed80f2668",
    ),
)


def path(j):
    if j not in range(8):
        raise ValueError("Invalid panel")
    return source.ROOT / f"rtm-autoresearch-{5509 + j}-confirmation-hidden.npz"


def weights():
    locks = pred.locks()[1]
    items = []
    for seed, key in zip(pred.dual.train.SEEDS, locks, strict=True):
        p = pred.MODELS[1].output(seed)
        assert pred.sha(p) == key
        with np.load(p) as f:
            items.append(torch.from_numpy(f["w_internal"]))
    return locks, items


def scales(net):
    z = torch.from_numpy(np.random.default_rng(SEED).normal(0, 0.1, (512, 8, 2)))
    old, hidden = net.read(z)

    def rms(x):
        return x.square().mean().sqrt()

    norms = torch.stack(
        [
            rms(x)
            for x in (
                old[:, pred.dual.SLOTS],
                hidden,
                *controls(z, net.attention.mass, net.projected),
            )
        ]
    )
    assert torch.isfinite(norms).all() and (norms > 0).all()
    return norms.numpy(), (norms[0] / norms[1:]).numpy()


def check(reader, net, z, scale):
    # Actual attention injection with the expanded readout, including both ablations.
    with patch.object(reader, "head", net.head):
        raw = reader.full(pred.model.net.corners(z))
    both, first, second, empty = raw.chunk(4)
    ref = (both - first) - (second - empty)
    words = ref[:, :4]
    ori, wide = net.read(z)

    def bound(x):
        return float(x.abs().max())

    return [
        bound((words - words.mean(-1, keepdim=True)) / net.scale - ori),
        bound((ref[:, 4:] - wide) * scale),
        *(
            bound(net.score(z * z.new_tensor(a), "internal") * scale)
            for a in ([1, 0], [0, 1])
        ),
    ]


def panel(j, reader, net, locks, ws, setup):
    start = perf_counter()
    group, i = divmod(j, 4)
    files = [source.ROOT / f"rtm-autoresearch-{x}.npz" for x in INPUTS[group]]
    assert tuple(map(source.sha, files)) == LOCKS[group]
    with np.load(files[0]) as z, np.load(files[1]) as f:
        batch = torch.from_numpy(refresh.rotate(z[f"table{i}"])[[0, 2]])
        ref = f[f"scores{i}"][[0, 2], :, :, 0]
        assert tuple(f["weights"]) == tuple(locks)
    n = batch.shape[2]
    rms, scale = scales(net)
    reads = np.empty((2, 3, 5, n, 16))
    errors = np.zeros((5, 5))
    times = np.zeros((5, 3))
    flat = batch.reshape(-1, 2, 8)
    probes = batch[:, :, [0, n - 1]].reshape(-1, 2, 8)
    for k, w in enumerate(ws):
        now = perf_counter()
        writes = pred.model.write(flat, w)
        times[k, 0] = perf_counter() - now
        now = perf_counter()
        runs = [net.read(x) for x in writes.split(256)]
        words, wide = [torch.cat(x) for x in zip(*runs, strict=True)]
        reads[:, :, k] = (wide * scale[0]).reshape(2, 3, n, 16).numpy()
        times[k, 1] = perf_counter() - now
        now = perf_counter()
        direct = controls(writes, net.attention.mass, net.projected)
        assert all(torch.isfinite(x).all() for x in direct)
        times[k, 2] = perf_counter() - now
        errors[k, 0] = np.abs(
            words[:, pred.dual.SLOTS].reshape(2, 3, n, 2).numpy() - ref[:, :, k]
        ).max()
        errors[k, 1:] = check(reader, net, pred.model.write(probes, w), scale[0])
        print(j, k, errors[k].tolist(), flush=True)
        assert errors[k, :3].max() < 1e-8 and errors[k, 3:].max() < 1e-10
    assert np.isfinite(reads).all()
    return {
        "registration": REG,
        "run": 5509 + j,
        "revision": REVISION,
        "source": LOCKS[group],
        "weights": locks,
        "seed": SEED,
        "rms": rms,
        "scale": scale,
        "kinds": KINDS,
        "mass": net.attention.mass.numpy(),
        "projected": net.projected.numpy(),
        "basis": net.basis.numpy(),
        "reads": reads,
        "errors": errors,
        "timing": times,
        "axes": "state order seed row hidden",
        "setup": setup,
        "wall": perf_counter() - start,
    }


@torch.no_grad()
def run(model, indices):
    start = perf_counter()
    locks, ws = weights()
    with torch.enable_grad():
        reader = pred.model.net.Reader(model)
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    net = WideInteraction(reader)
    setup = perf_counter() - start
    for j in indices:
        dest = path(j)
        if dest.exists():
            raise FileExistsError(dest)
        data = panel(j, reader, net, locks, ws, setup)
        after = reader.base.net.ordinary()
        assert torch.equal(before, after)
        with dest.open("xb") as f:
            np.savez_compressed(f, ordinary=[6, 0], **data)
        print(dest.name, source.sha(dest), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("indices", type=int, nargs="*", choices=range(8))
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.model, args.indices or range(8))
