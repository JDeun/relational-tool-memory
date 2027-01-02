"""R2054. Two direct approximations fitted only to frozen training readouts."""

import sys

import numpy as np
import rtm_carry_transfer_size_trial as size
import torch

sha = size.trial.sha
PATH = size.frozen.PATH.with_name("rtm-autoresearch-2054-size-basis.npz")
SIZES = ("small", "large")


def context(x):
    u = x[:, 1]
    z = u[:, 2]
    assert np.isin(u[:, 4], (0, 1)).all() and (z > 0).all() and (z < 1).all()
    return np.column_stack([np.ones(len(x)), u[:, 4], 4 * z * (1 - z), u[:, 1]])


def interaction(x):
    return np.einsum("bi,bj->bij", x[:, 0], x[:, 1]).reshape(len(x), 64)


def extended(x):
    return np.einsum("bi,bj->bij", context(x), interaction(x)).reshape(len(x), 256)


def project(x, target, mass):
    assert mass.shape == (len(x),) and (mass > 0).all()
    assert target.shape == (len(x), 2)
    design = extended(x)
    scale = np.sqrt(mass[:, None])
    beta, _, rank, singular = np.linalg.lstsq(
        design * scale, target * scale, rcond=1e-10
    )
    small = np.stack(
        [size.reference.fit.distill(x, t, mass)[0].ravel() for t in target.T], axis=1
    )

    def loss(p):
        return np.average((p - target) ** 2, weights=mass, axis=0)

    old = loss(design[:, :64] @ small)
    new = loss(design @ beta)
    assert (new <= old + 1e-13).all()
    return {
        "simple": small,
        "extended": beta,
        "rank": np.array(rank),
        "singular": singular,
        "trainingMSE": np.stack([old, new]),
    }


def prepare(lock):
    assert sha(size.frozen.PATH) == lock and sha(size.reference.fit.PATH) == size.SMALL
    batch, _, _, w, _ = size.model.inputs()
    x = batch[0][batch[-1]].numpy()
    mass = w[None, :, None].expand_as(batch[-1])[batch[-1]].numpy()
    with np.load(size.frozen.PATH) as large, np.load(size.reference.fit.PATH) as small:
        assert str(large["weights"]) == size.size.LOCK == str(small["source"])
        assert str(large["source"]) == size.model.LOCK
        teachers = np.column_stack([small["teacher"], large["teacher"]])
        doc = project(x, teachers, mass)
        np.testing.assert_allclose(
            doc["simple"][:, 0], small["coefficients"][1].ravel(), rtol=1e-6, atol=1e-7
        )
    doc.update(source=np.array(lock), prior=np.array(size.SMALL), names=np.array(SIZES))
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare(sys.argv[1])
    size.model.source.data.data.save(PATH, doc)
    print(doc["rank"], doc["trainingMSE"])
