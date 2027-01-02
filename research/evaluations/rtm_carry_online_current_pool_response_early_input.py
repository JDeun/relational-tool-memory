"""R3051. Deduplicate verification-only inputs without labels or follow-up responses."""

import numpy as np
import rtm_carry_online_current_pool_response_export as old
import rtm_carry_online_current_verification_regimes as archive

PATH = old.ROOT / "rtm-autoresearch-3051-early-input.npz"


def prepare():
    assert old.sha(old.READ) == old.SOURCE and old.sha(old.FIT) == old.TRAIN
    with np.load(old.READ) as r, np.load(old.FIT) as f:
        idx, u, w = r["index"], r["inputs"], f["internal"]
    values = []
    for i, n in enumerate(archive.TRIALS):
        _, stops, raw, _, _ = archive.inputs(n)
        raw[..., 1, 4] = 0.0
        np.testing.assert_array_equal(raw, u[idx[i, ..., 1]])
        h, p = np.indices(stops.shape[1:])
        values.append(np.stack([idx[i, h, p, stop, 1] for stop in stops], 1))
    indices = np.stack(values)
    assert indices.shape == (5, 256, 2, 9)
    unique, inverse = np.unique(indices.ravel(), return_inverse=True)
    inverse = inverse.reshape(indices.shape)
    x = u[unique]
    np.testing.assert_array_equal(x[inverse], u[indices])
    assert np.isfinite(x).all() and np.isfinite(w).all() and not x[:, 1, 4].any()
    return (
        {"x": x, "w": w, "source": np.array(old.SOURCE), "train": np.array(old.TRAIN)},
        unique,
        inverse,
    )


if __name__ == "__main__":
    out, _, _ = prepare()
    with PATH.open("xb") as f:
        np.savez_compressed(f, **out)
    print(len(out["x"]), old.sha(PATH))
