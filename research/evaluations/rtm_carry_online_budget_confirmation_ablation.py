"""R5507. Change the relation inputs without refitting the internal readout."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_protected as prior
import torch

pool = prior.old.pool
REG = "0dd924eb1d3429e71be1a73c9d1f012865ee0a4c"
LOCK = "0fbcf5274bcfc37aac67ab4a957d438a36af9ecf754744390fba024bf060f8b9"
DEST = prior.old.ROOT / "rtm-autoresearch-5507-confirmation-ablation.json"
UNCHANGED = [0, 1, 6]
ALTERED = [2, 3, 4, 5]


def freeze(heads):
    if len(heads) != 7:
        raise ValueError("Missing head")
    return [heads[0] if i in ALTERED else h for i, h in enumerate(heads)]


def checked(streams):
    current = None
    for seed, j, x, q, w in streams:
        if j == 0:
            current = (seed, x.reshape(*x.shape[:-1], 3, 12))
        if j in ALTERED:
            if current is None or seed != current[0]:
                raise ValueError("No original")
            z = x.reshape(*x.shape[:-1], 3, 12)
            first = current[1]
            if not torch.equal(z[..., :6], first[..., :6]):
                raise ValueError("Common features changed")
            if j == 2 and z[..., 6:].any():
                raise ValueError("Removal failed")
            if j == 3 and (
                not torch.equal(z[..., 6:8], z[..., 8:10])
                or not torch.equal(z[..., 6:8], first[..., 6:8])
                or z[..., 10:].any()
            ):
                raise ValueError("Original state mismatch")
            if j in (4, 5) and not torch.equal(
                z[..., 6:], first[..., 6:].roll(-1 if j == 4 else 1, 0)
            ):
                raise ValueError("Order mismatch")
        yield seed, j, x, q, w


def decompose(current, trained):
    if (
        current.shape != trained.shape
        or current.shape[-2:] != (7, 6)
        or not (np.isfinite(current).all() and np.isfinite(trained).all())
    ):
        raise ValueError("Unexpected score grid")
    np.testing.assert_allclose(
        current[..., UNCHANGED, :], trained[..., UNCHANGED, :], atol=1e-12, rtol=0
    )
    change = current[..., ALTERED, :] - current[..., 0:1, :]
    refit = trained[..., ALTERED, :] - current[..., ALTERED, :]
    total = trained[..., ALTERED, :] - trained[..., 0:1, :]
    error = float(abs(change + refit - total).max())
    if error >= 1e-12:
        raise ValueError("Decomposition failed")
    return change, refit, total, error


class Study(prior.Study):
    def __call__(self, i, t, d, lab, streams, heads, values):
        super().__call__(i, t, d, lab, checked(streams), freeze(heads), values)

    def analyze(self, labs, ref):
        assert (self.seen == 5).all()
        den = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
        blocks = self.out[..., :8, :, :].reshape(4, 2, 2, 2, 4, 7, 6).transpose(
            0, 3, 1, 2, 4, 5, 6
        ) / (32 * 64)
        guards = (
            self.out[..., 8:, :, :]
            .sum(0)
            .reshape(2, 2, 2, 6, 7, 6)
            .transpose(2, 0, 1, 3, 4, 5)
            / den[:, None, None, :, None, None]
        )
        env = blocks.mean((0, 2, 3, 4))
        means = env.mean(0)
        np.testing.assert_allclose(
            env, guards[:, :, :, 0].mean((1, 2)), atol=1e-12, rtol=0
        )
        harm = (guards[:, :, :, 1:] < -1e-12).sum((0, 1, 2, 3))
        errors = {}
        for name, x in (("blocks", blocks), ("guards", guards)):
            errors[name] = decompose(x, np.asarray(ref[name]))[-1]
        change, refit, total, errors["means"] = decompose(means, np.array(ref["means"]))
        return {
            "means": means.tolist(),
            "byEnvironment": env.tolist(),
            "harm": harm.tolist(),
            "blocks": blocks.tolist(),
            "guards": guards.tolist(),
            "counts": self.counts.tolist(),
            "inputEffect": change.tolist(),
            "refitEffect": refit.tolist(),
            "totalEffect": total.tolist(),
            "errors": errors,
            "dependenceCheck": bool(
                (change[:, 0] < 0).all() and (harm[0, 0] <= harm[ALTERED, 0]).all()
            ),
        }


def report(root):
    assert pool.source.sha(prior.DEST) == LOCK
    ref = json.loads(prior.DEST.read_text())
    assert ref["names"] == [
        "internal",
        "direct",
        "off",
        "original",
        "left",
        "right",
        "raw",
    ]
    assert tuple(ref["policies"]) == prior.POLICIES
    results = {}
    for new, key in enumerate(("R5264", "R5473")):
        study = Study()
        labs, _ = pool.replay(new, root, prior.old.ROOT, study)
        results[key] = study.analyze(labs, ref[key])
    return {
        "run": 5507,
        "registration": REG,
        "source": LOCK,
        "names": ref["names"],
        "policies": prior.POLICIES,
        "windows": ref["windows"],
        "axes": ref["axes"]
        | {"effects": "altered input (off, original, left, right) policy"},
        "definition": "input = altered - internal, refit = retrained - altered, total = retrained - internal",
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(parser.parse_args().root)
    pool.prev.cache.write(DEST, result)
    print([result[k]["dependenceCheck"] for k in ("R5264", "R5473")])
