"""R1859. Choose a non-target inspection to separate change from verifier fault."""

import numpy as np
import rtm_carry_probe_policy as study
import torch

source = study.study
PATH = source.PATH.with_name("rtm-autoresearch-1859-excursion.npz")


def select(law):
    table = law[..., 1:, :].sum(-1).clip(min=0)
    bits = np.array([source.information(x) for x in table.reshape(-1, 2, 2)]).reshape(
        table.shape[:-2]
    )
    win = bits >= bits.max(-1, keepdims=True) - 1e-12
    return bits, win / win.sum(-1, keepdims=True)


def prepare():
    assert study.b.decoder.sha256_file(source.PATH) == study.raw.price.LOCK
    with np.load(source.PATH, allow_pickle=False) as f:
        raw = f["replies"]
        steps = f["steps"]
    assert raw.shape == (384, 8, 3, 2, 3, 2)
    info, actions = map(
        np.stack,
        zip(*(select(study.rechannel(raw, e)) for e in (0.01, 0.05)), strict=True),
    )
    np.testing.assert_allclose(actions.sum(-1), 1.0, rtol=0, atol=1e-12)
    return {
        "source": np.array(study.raw.price.LOCK),
        "steps": steps,
        "info": info,
        "actions": actions,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(study.b.decoder.sha256_file(PATH), doc["actions"].mean((1, 2)))
