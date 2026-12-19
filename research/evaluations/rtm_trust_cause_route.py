"""R1693. Freeze routes based on the latest actual check or current cause odds."""

import numpy as np
import rtm_trust_cause_route_limit as limit
import torch

seal, old = limit.seal, limit.old
LAST = "ec7eb24b92b82fdd3d091b2c127e5317ef12121dc3083cbdf1025d5b3059b661"
PATH = seal.root / "rtm-autoresearch-1693-route.npz"
MODES = ("latest", "opposite", "current", "reverse")


def routes(delta, c):
    return np.stack(
        [
            np.where(t == 0, 0, np.where(t > 0, 1, 2))
            for t in map(old.direction, (delta, -delta, c - 0.5, 0.5 - c))
        ]
    )


def prepare():
    key, p, c = limit.forecasts()
    assert seal.sha(old.PATH) == LAST
    with np.load(old.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == key
        delta = f["delta"].reshape(c.shape)
    r = routes(delta, c)
    out = {}
    for k in limit.KINDS:
        options = limit.options(p, k)
        for i, name in enumerate(MODES):
            v = np.take_along_axis(options, r[i : i + 1], axis=0)[0]
            np.testing.assert_array_equal(v, np.choose(r[i], options))
            out[k + "_" + name] = v
    predictions = np.stack(list(out.values()))
    assert predictions.shape == (24, 8, 32, 64)
    return {
        "source": np.array(key),
        "names": np.array(list(out)),
        "routes": r,
        "tool": predictions,
        "dependencies": np.array([LAST, old.LOCK, limit.LOCK]),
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
    print(seal.sha(PATH))
