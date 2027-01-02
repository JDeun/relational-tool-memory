"""Check the effect of replay alignment without reading any query labels."""

from pathlib import Path

import numpy as np
import rtm_repair_memopos_data as src
from rtm_repair_memobind_policy import choose, gap

OLD = (
    "ca69a7138846bdd04ddeedf1e24bd5d6de048f966ee4849a8aca13cd860c0942",
    "d34e7b8f42f42334c5d882358c777b7ff9b9d7d1f4d15dca7d0c6665e164ff31",
)


SECOND = (
    "3322200e8572b9f98dc0c13ef0366ce979c56061b72ca6a2fa2301c3e369a71d",
    "abd163ed93adfe90f5dc13426a360cd95d4e7a4f9be15b42b3332159fd2006a3",
)


def check_ties(d, second, new):
    # The final fix applies to inference only. Compare the trained readers, every
    # input, and every non-collision logit for each representation separately.
    assert set(second) == set(new)
    for k, v in second.items():
        if k not in ("seconds", "logits", "scaledLogits"):
            np.testing.assert_array_equal(v, new[k], err_msg=k)
    a, b = second["logits"], new["logits"]
    np.testing.assert_array_equal(a[0], b[0])
    effects = []
    for key, paths in (("oldPhi", [2, "scaled"]), ("testPhi", [1, *range(3, 13)])):
        y = d[key][:, 2]
        same = np.repeat((y[:, 0] == y[:, 1]).all(1), 32)
        for k in paths:
            u, v = (
                (second["scaledLogits"], new["scaledLogits"])
                if k == "scaled"
                else (a[k], b[k])
            )
            np.testing.assert_array_equal(u[:, ~same], v[:, ~same], err_msg=str(k))
            expected = np.zeros_like(v[:, same]) if k == 4 else b[0][:, same]
            np.testing.assert_array_equal(v[:, same], expected, err_msg=str(k))
            if k in (1, 2, "scaled"):

                def read(x):
                    return choose(gap((x.astype(float) - b[0]).reshape(2, 512, 2, 2)))

                effects.append(int(np.count_nonzero(read(u) != read(v))))
    return effects


def compare(first, corrected):
    # Training weights, inputs and all other response paths must match.
    for k, v in first.items():
        if k not in ("seconds", "parameters", "logits"):
            np.testing.assert_array_equal(v, corrected[k], err_msg=k)
    np.testing.assert_array_equal(first["parameters"], corrected["parameters"][:3])
    a, b = (x["logits"] for x in (first, corrected))
    keep = np.arange(13) != 3
    np.testing.assert_array_equal(a[keep], b[keep])
    external = [
        choose(gap(t[3].reshape(2, 512, 2, 2)) - gap(t[0].reshape(2, 512, 2, 2)))
        for t in (a, b)
    ]
    return float(abs(a[3] - b[3]).max()), int(
        np.count_nonzero(external[0] != external[1])
    )


if __name__ == "__main__":
    for i, name in enumerate(src.MODELS):
        f = src.file(7489 + i, name)
        previous = src.io.load(Path(__file__).parent / f.name, OLD[i])
        new = src.io.load(f, src.PINS[7489 + i])
        intermediate = src.io.load(
            Path(__file__).parent.parent / "memopos-2a01f5ae" / f.name, SECOND[i]
        )
        d = src.io.load(src.DEST, src.PINS[7488])
        print(name, "external max and changed votes", *compare(previous, intermediate))
        print(
            name,
            "tie guard changed votes (padded, scaled, position)",
            check_ties(d, intermediate, new),
        )
