"""R9076. Four past measurements per address, complementary actions, same case label."""

import numpy as np
import rtm_repair_memodaytenantflip_data as data


def design():
    rng = np.random.default_rng(907502)
    # First edge is shared, second edge swaps action assignments between tenants.
    codes = rng.choice(1000000, 64, replace=False).reshape(32, 2)
    orientation = rng.integers(2, size=32)
    row = rng.integers(2, size=(2, 32))
    left = np.repeat(np.stack([codes, codes]), 2, axis=1)
    right = np.empty((2, 32, 2, 2), int)
    for t, i in np.ndindex(2, 32):
        idx = np.arange(2) ^ row[t, i]
        right[t, i, :, 0] = codes[i, idx]
        right[t, i, :, 1] = idx ^ orientation[i] ^ t
    right = right.repeat(2, axis=1)
    bad = np.zeros(32, bool)
    for j in (0, 16):
        bad[j + rng.choice(16, 8, replace=False)] = True
    damaged = right.copy()
    damaged[:, bad.repeat(2), :, 1] ^= 1
    return {"left": left, "right": np.stack((right, damaged, right))}


def report():
    return {
        "run": 9076,
        "registration": data.REG,
        "seed": 907502,
        "sources": [data.PINS[9075]],
        "layout": "Left by tenant, policy-language, Boolean input. Right by normal/damaged/restored, tenant, policy-language, row, (intermediate ticket, observed action).",
    }, design()


if __name__ == "__main__":
    data.io.save(data.file(9076, "extra"), *report())
