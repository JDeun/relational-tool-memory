"""R8140. Compare two calibration budgets on identical noisy service records."""

import numpy as np
from rtm_repair_memoorigin_filter import infer
from rtm_repair_memoorigin_policy import acquire


def env(seed):
    """R8131 source model with eight calibration events and two current reports."""
    rng = np.random.default_rng(seed)
    shared = rng.integers(2, size=1024)
    latent = rng.integers(2, size=(1024, 8))
    latent[shared == 1] = latent[shared == 1, :1]
    flags = rng.integers(2, size=(1024, 8, 10))
    errors = (
        rng.integers(16, size=flags.shape) < 1 + 6 * (flags ^ latent[..., None])
    ).astype(np.int64)
    changes = (rng.integers(4, size=(1024, 8, 2)) == 0).astype(np.int64)
    return shared, latent, flags, errors, changes


def sample(keys, seed):
    """Expose the public histories and freeze both sets of service decisions."""
    keys = np.asarray(keys)
    if (
        keys.shape != (1536, 8)
        or keys.dtype.kind not in "biu"
        or not np.isin(keys, (0, 1)).all()
    ):
        raise ValueError("Expected R8122 public binary records")
    _, _, flags, errors, changes = env(seed)
    # R8122 uses the same receipts for both southern phrasings. Read a
    # canonical display, indexed by the first and second service change.
    table = keys[512:1024].reshape(32, 4, 2, 2, 8)[:, :, 0, 0].astype(np.int64)
    state = changes @ np.array([2, 1])
    records = table[np.arange(1024)[:, None] // 32, state]
    exact = records[..., 4::2] ^ records[..., 5::2]
    np.testing.assert_array_equal(exact, changes)
    public = {
        "flag": flags[..., :8].copy(),
        "errors": errors[..., :8].copy(),
        "current": flags[..., 8:].copy(),
        "obs": exact ^ errors[..., 8:],
    }
    # Only the callback inside acquire can read a selected original bit.
    outputs = []
    for k in (4, 8):
        shown = dict(
            public, flag=public["flag"][..., :k], errors=public["errors"][..., :k]
        )
        outputs.append(acquire(shown, exact, infer))
    for field in ("pre", "paths", "choice", "review", "posterior"):
        public[field] = np.stack([x[field] for x in outputs])
    return public
