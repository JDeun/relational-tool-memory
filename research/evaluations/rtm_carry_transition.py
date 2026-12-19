"""R1620. Cancel output corrections at crossings, keeping all past state identical."""

import numpy as np
import rtm_carry_dual_score as previous
import torch

study, b = previous.study, previous.b
PATH = study.PATH.with_name("rtm-autoresearch-1620-transition.npz")
MODES = ("original", "rise", "either")
READERS = ("internal", "linear", "bilinear", "off")


def corrections(before, after):
    return np.stack((np.zeros_like(before), ~before & after, before ^ after))


def prepare():
    instant, carry, _, gates = previous.load()
    masks = corrections(*gates[:2])
    _, base = study.timed.inputs()
    assert masks.dtype == np.bool_ and masks.shape == (3, *base.shape)
    assert not (masks[1] & gates[0]).any()
    # Switching off either head never changes the persistent update stream.
    temporary = np.where(masks[:, None], base, instant)
    persistent = np.where(masks[:, None], base, carry[0])
    np.testing.assert_array_equal(temporary[0], instant)
    np.testing.assert_array_equal(persistent[0], carry[0])
    for j in range(len(instant)):
        for k in range(len(instant)):
            source = study.combine(gates[0], instant[j], carry[0, k])
            out = study.combine(gates[0], temporary[:, j], persistent[:, k])
            np.testing.assert_array_equal(out, np.where(masks, base, source))
    return {
        "temporary": temporary,
        "persistent": persistent,
        "gate": gates[0],
        "masks": masks,
        "source": np.array(previous.LOCK),
        "names": np.array(MODES),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **result)
    with np.load(PATH, allow_pickle=False) as data:
        for k, v in result.items():
            np.testing.assert_array_equal(data[k], v)
    print(b.decoder.sha256_file(PATH), result["masks"].sum((1, 2, 3)))
