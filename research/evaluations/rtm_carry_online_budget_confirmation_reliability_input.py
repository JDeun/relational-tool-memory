"""R5606. Counts, past rule and observed replies, without reliability labels."""

import itertools
import json

import numpy as np
import rtm_carry_online_budget_confirmation_reliability_reference as ref
import rtm_carry_online_budget_confirmation_validity_input as previous
import rtm_carry_online_budget_confirmation_validity_read as valid

REG = "cfd17d84354ea68c6d4c9ef4e77b77f41f740f6a"
LOCK = "c1855ebbbfb2434bbcf8794b242895e710871b17dba2383185892a618d87bced"
ROOT = previous.ROOT
DEST = ROOT / "rtm-autoresearch-5606-confirmation-reliability-input.npz"
TRAIN = (0, 1, 2, 8)
TEST = (4, 16)
KEYS = tuple((d, n, k) for d in (0, 1) for n in ref.SIZES for k in range(n + 1))
BITS = np.array(list(itertools.product((0, 1), repeat=3)), int)


def record(d, n, k):
    if d not in (0, 1) or not 0 <= k <= n <= 16:
        raise ValueError("Invalid past counts")
    e, r, q = BITS.T
    a = np.zeros((4, 8, 2, 8))
    a[..., 0, 0] = 1
    a[..., 0, 4] = 0.25 + 0.5 * e
    a[..., 0, 7] = 0.5
    rel = a[..., 1, :]
    rel[..., 0] = 1
    rel[..., 1] = 2 * r - 1
    rel[1:, :, 3] = 1
    rel[1, :, 2] = 2 * q - 1
    rel[2, :, 2] = -rel[1, :, 2]
    rel[3, :, 2] = -rel[2, :, 2]
    rel[..., 4:7] = [k / 16, (n - k) / 16, d]
    return a


def generate():
    assert (
        valid.read.sha(previous.DEST) == valid.LOCK and valid.read.sha(ref.DEST) == LOCK
    )
    parent = json.loads(ref.DEST.read_text())
    assert parent["pass"] and parent["maxError"] == 0
    x = np.stack([record(*key) for key in KEYS])
    np.testing.assert_array_equal(x[:, 0, ::2], x[:, 0, 1::2])
    np.testing.assert_array_equal(x[:, 1], x[:, 3])
    np.testing.assert_array_equal(x[:, 2], x[:, 1, np.arange(8) ^ 1])
    # Grouping by observable fields must erase future replies and the target.
    assert len(np.unique(x.reshape(-1, 16), axis=0)) == len(KEYS) * 12
    for d, n, k in KEYS:
        rows = parent[tuple(ref.LAWS)[d]][str(n)]["counts"][k]["rows"]
        np.testing.assert_array_equal(
            BITS, [[a[b] for b in ("e", "r", "q")] for a in rows]
        )
    with np.load(previous.DEST) as f:
        locked = {
            n: f[n]
            for n in ("weights", "w", "legacy", "check", "scales", "calibration")
        }
    return valid.read.write_arrays(
        DEST,
        run=5606,
        registration=REG,
        source=LOCK,
        previous=valid.LOCK,
        x=x.reshape(-1, 2, 8),
        keys=KEYS,
        bits=BITS,
        axes="(switch, history length, match count) stage observation record feature",
        training=TRAIN,
        test=TEST,
        **locked,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(generate())
