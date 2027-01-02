"""R1773. Previous verified intervention at receipt time and current reply contrast."""

import numpy as np
import rtm_trust_cause_sensitivity as fit
import torch

reader = fit.reader
PATH = reader.root / "rtm-autoresearch-1773-consecutive.npz"
HELD = "208afe780e21a0aecdd4b0cf48dc5cc4c646ddac7f58c27f64ace853ffa01e76"


def contrasts(check, z):
    n, t = check.shape
    assert z.shape == (3, n, t, 4, 2)
    index = check.cumsum(1) - 1
    latest = np.maximum.accumulate(np.where(check, np.arange(t), -1), axis=1)
    rows = np.arange(n)[:, None]
    prev = np.where(index >= 1, latest[rows, np.maximum(0, latest - 1)], -1)
    assert (prev[index >= 1] < latest[index >= 1]).all()
    source = z[0] - z[2]
    past = source[rows, prev.clip(min=0)]
    past[prev < 0] = 0
    current = z[:2] - z[2]
    current[:, index < 0] = 0
    return prev, past, current


def validate(check, z, prev, past, current):
    # Independent chronological scan: replace past only when a new check arrives.
    for i, flags in enumerate(check):
        earlier = now = -1
        for t, yes in enumerate(flags):
            if yes:
                earlier, now = now, t
            assert prev[i, t] == earlier
            if earlier >= 0:
                assert np.array_equal(past[i, t], z[0, i, earlier] - z[2, i, earlier])
            else:
                assert not past[i, t].any()
    for cut in (1, 16, 32, 48, 63):
        modified = z.copy()
        modified[:2, :, cut:] = z[1::-1, :, cut:]
        flags = check.copy()
        flags[:, cut:] = False
        a, b, c = contrasts(flags, modified)
        np.testing.assert_array_equal(prev[:, :cut], a[:, :cut])
        np.testing.assert_array_equal(past[:, :cut], b[:, :cut])
        np.testing.assert_array_equal(current[:, :, :cut], c[:, :, :cut])
    for k in range(8):
        mask = (check.cumsum(1) - 1) == k
        modified = z.copy()
        modified[:2, mask] = z[1::-1, mask]
        _, b, c = contrasts(check, modified)
        np.testing.assert_array_equal(b[mask], past[mask])
        np.testing.assert_array_equal(c[:, mask], current[::-1, mask])
    for v in (current, past):
        np.testing.assert_allclose(v.sum((-1, -2)), 0, rtol=0, atol=1e-10)


def prepare():
    assert reader.sha(reader.panel.PATH) == HELD
    out = {"train": np.array(fit.early.seal.hist.TRAIN), "held": np.array(HELD)}
    for name, d in (("train", fit.early.read(True)), ("held", reader.inputs()[1])):
        check, _, _, _, z = d
        prev, past, current = contrasts(check, z)
        validate(check, z, prev, past, current)
        out[name + "Previous"] = prev
        out[name + "Past"] = past
        out[name + "Current"] = current
        print(
            name,
            int((prev >= 0).sum()),
            int((abs(past).sum((-2, -1)) > 1e-10).sum()),
            flush=True,
        )
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    fit.data.train.pairs.base.save(prepare(), PATH)
