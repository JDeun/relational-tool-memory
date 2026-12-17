"""R1592. Conditional predictions before revealing activity or cause labels."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_onset as onset
import torch

b, root, prior = onset.b, onset.root, onset.timing.prior
PATH = root / "rtm-autoresearch-1592-condition.json.gz"


def condition(joint):
    assert joint.shape[-2:] == (3, 2) and joint.min() >= 0
    np.testing.assert_allclose(joint.sum((-2, -1)), 1, atol=1e-12, rtol=0)
    mass = joint.sum(-1)
    base = joint[..., 1].sum(-1)

    def divide(num, den):
        return np.divide(
            num,
            den,
            out=np.broadcast_to(base[..., None], num.shape).copy(),
            where=den > 0,
        )

    states = divide(joint[..., 1], mass)
    active = divide(
        joint[..., 1:, 1].sum(-1, keepdims=True), mass[..., 1:].sum(-1, keepdims=True)
    )
    np.testing.assert_allclose((mass * states).sum(-1), base, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        (mass[..., 1:] * states[..., 1:]).sum(-1),
        active[..., 0] * mass[..., 1:].sum(-1),
        rtol=0,
        atol=1e-12,
    )
    return np.concatenate((base[..., None], states, active), axis=-1), mass


def prepare(folder):
    mix, ref = onset.inputs()
    joint = np.stack(
        [prior.run(row, mix[None])[0][0] for row in prior.records(folder, 4, 16)]
    ).reshape(*ref.shape, 3, 2)
    values, mass = condition(joint)
    assert not mass[:, :, 0, 1:].any()
    error = float(abs(values[..., 0] - ref).max())
    assert error < 1e-12 and values.min() >= 0 and values.max() <= 1
    return {
        "run": 1592,
        "source": onset.timing.TIMING,
        "error": error,
        "mass": mass.tolist(),
        "predictions": values.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare(parser.parse_args().folder)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(onset.timing.digest(doc), doc["error"])
