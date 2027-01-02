"""R2093. Reconstruct both sizes and fixed gains without opening target labels."""

import sys

import numpy as np
import rtm_carry_online_adapter_score as prior
import rtm_carry_online_large as transfer
import torch

model = transfer.model
PATH = transfer.PATH.with_name("rtm-autoresearch-2093-scale.npz")
VARIANTS = ("small1", "small4", "large1", "large4")
NAMES = (*model.NAMES, "small1", "small4", "large1")


def predictions(scores, held, base, gain):
    _, mass, hit, keep, steps = held
    forecast = base.copy()
    for k, s in zip(transfer.KINDS, scores, strict=True):
        z = torch.from_numpy(s) * gain
        forecast[model.NAMES.index(k)] = model.project(z, mass, hit, keep, steps)
        if k == "internal":
            forecast[model.NAMES.index("latest")] = model.project(
                z, mass, hit, keep, steps, latest=True
            )
    return forecast


def prepare(lock):
    assert model.sha(transfer.PATH) == lock
    with np.load(transfer.PATH) as f:
        assert (
            str(f["source"]) == transfer.INPUT and str(f["weights"]) == transfer.WEIGHTS
        )
        assert str(f["revision"]) == transfer.size.REVISION
        assert tuple(f["names"]) == transfer.KINDS
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        assert f["seconds"].shape == (4,) and (f["seconds"] > 0).all()
        assert f["scale"].shape == (2,) and (f["scale"] > 0).all()
        large = f["scores"]
        assert (
            large.shape == (4, 384, 9, 8)
            and np.isfinite(large).all()
            and abs(large[-1]).max() < 1e-10
        )
    base, old = prior.validate(transfer.BASE)
    _, held = model.load(transfer.INPUT)
    with np.load(model.PATH) as f:
        small = f["scores"][[model.NAMES.index(k) for k in transfer.KINDS]]
    data = np.stack(
        [predictions(z, held, base, g) for z in (small, large) for g in (1, 4)]
    )
    np.testing.assert_allclose(data[0], base, rtol=0, atol=1e-12)
    off = data[:, model.NAMES.index("relationOff")]
    np.testing.assert_allclose(
        off, np.broadcast_to(base[7], off.shape), rtol=0, atol=1e-10
    )
    assert np.isfinite(data).all() and -1e-12 <= data.min() <= data.max() <= 1 + 1e-12
    for i, t in enumerate(old["steps"]):
        for j, end in enumerate([*t, 64]):
            start = t[j - 1] if j else 0
            _, idx, inv = np.unique(
                old["flips"][i] % (1 << j), return_index=True, return_inverse=True
            )
            q = data[:, :, i, :, start:end]
            np.testing.assert_allclose(q, q[:, :, idx][:, :, inv], rtol=0, atol=1e-10)
    return {
        "source": np.array(lock),
        "previous": np.array(transfer.BASE),
        "forecast": data,
        "variants": np.array(VARIANTS),
        "names": np.array(model.NAMES),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1]))
