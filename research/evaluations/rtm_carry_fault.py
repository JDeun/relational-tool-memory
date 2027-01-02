"""R1622. Freeze complementary cancellations using only observable evidence."""

import numpy as np
import rtm_carry_transition_score as previous
import torch

study, b = previous.study, previous.b
PATH = previous.trial.PATH.with_name("rtm-autoresearch-1622-fault.npz")
MODES = ("fault", "other")


def split(rise, law):
    assert law.shape == (*rise.shape, 3, 2)
    mass = law.sum(-1)
    fault = mass[..., 2] > mass[..., 1]
    return np.stack((rise & fault, rise & ~fault))


def freeze(path, values):
    if not path.exists():
        with path.open("xb") as f:
            np.savez_compressed(f, **values)
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == set(values)
        for k, v in values.items():
            np.testing.assert_array_equal(data[k], v)
    print(b.decoder.sha256_file(path))


def prepare():
    temporary, persistent, gate, masks = previous.load()
    data, x = study.timing.trial.read()
    law = x.numpy().reshape(*gate.shape, 3, 2)
    pre = np.array([r["before"] for r in data["sets"][4:]]).reshape(law.shape)
    before, after, _ = study.route(*(v[..., 1:, :].sum((-1, -2)) for v in (pre, law)))
    np.testing.assert_array_equal(gate, before)
    np.testing.assert_array_equal(masks[1], ~before & after)
    subset = split(masks[1], law)
    assert not (subset & gate).any()
    np.testing.assert_array_equal(subset.sum(0), masks[1])
    values = np.where(subset[:, None], temporary[1], temporary[0])
    for j in range(6):
        for k in range(6):
            p = study.combine(gate, values[:, j], persistent[0, k])
            ref = study.combine(gate, temporary[:2, j], persistent[:2, k])
            np.testing.assert_array_equal(p.sum(0), ref.sum(0))
    # Only temporary reads differ. The hash pins all retained predictions.
    return {
        "temporary": values,
        "masks": subset,
        "source": np.array(previous.LOCK),
        "names": np.array(MODES),
        "timing": np.array(study.timing.trial.TRAIN),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    values = prepare()
    freeze(PATH, values)
    print(values["masks"].sum((1, 2, 3)))
