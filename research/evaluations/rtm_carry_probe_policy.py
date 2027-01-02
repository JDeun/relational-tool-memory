"""R1633. Forecast only the current request under each isolated observation branch."""

import numpy as np
import rtm_carry_probe_receipts as raw
import torch

b, study = raw.b, raw.study
LOCK = "0a7e9b45df5ca7aed46197ffff3ed67c1c5711bd9fb6e603c82b6adf19377c1d"
PATH = study.PATH.with_name("rtm-autoresearch-1633-probe.npz")


def rechannel(values, error):
    assert values.shape[-3:] == (2, 3, 2) and 0.01 <= error < 0.5
    # Undo the original symmetric error and apply the specified channel.
    denoised = (values - 0.01 * values.sum(-3, keepdims=True)) / 0.98
    assert denoised.min() >= -1e-13
    result = (1 - 2 * error) * denoised + error * denoised.sum(-3, keepdims=True)
    np.testing.assert_allclose(result.sum(-3), values.sum(-3), atol=1e-12, rtol=0)
    return result


def choose(replies, bits):
    assert bits.shape == replies.shape[:-3] and np.isin(bits, [0, 1]).all()
    mass = np.take_along_axis(replies, bits[..., None, None, None], axis=-3).squeeze(-3)
    return mass / mass.sum((-1, -2), keepdims=True)


def prepare():
    assert (
        b.decoder.sha256_file(raw.PATH) == LOCK
        and b.decoder.sha256_file(study.PATH) == raw.price.LOCK
    )
    doc = b.fresh.read(raw.PATH)
    assert doc["source"] == raw.price.LOCK
    with np.load(study.PATH, allow_pickle=False) as f:
        replies, actions, steps = f["replies"], f["actions"], f["steps"]
        assert tuple(f["names"]) == study.NAMES
    records = doc["records"]
    bits = np.array(
        [
            [[v["bit"] for v in check] for check in profile]
            for rec in records
            for profile in rec["profiles"]
        ]
    )
    assert bits.shape == (384, 8, 3)
    np.testing.assert_allclose(rechannel(replies, 0.01), replies, rtol=0, atol=1e-12)
    q = np.stack([choose(arm, bits) for arm in (replies, rechannel(replies, 0.05))])
    _, x = study.timing.read()
    law = x.numpy().reshape(384, 64, 3, 2)
    np.testing.assert_allclose(
        q[0, :, :, 0], law[np.arange(384)[:, None], steps], rtol=0, atol=1e-11
    )
    forecasts = q[..., 1].sum(-1)
    assert 0 <= forecasts.min() <= forecasts.max() <= 1
    return {
        "law": q,
        "predictions": forecasts,
        "bits": bits,
        "actions": actions,
        "steps": steps,
        "names": np.array(study.NAMES),
        "errors": np.array([0.01, 0.05]),
        "source": np.array(LOCK),
        "choices": np.array(raw.price.LOCK),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **result)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in result.items():
            np.testing.assert_array_equal(v, f[k])
    print(b.decoder.sha256_file(PATH))
    print((result["bits"][:, :, 1:] != result["bits"][:, :, :1]).sum((0, 1)))
