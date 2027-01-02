"""R1310. Enumerate common-prefix feasibility for eight fixed inspection paths."""

import numpy as np
import rtm_trust_reroute as study
import torch

b, digest, plan = study.b, study.digest, study.plan
PATH = study.reserve.win.root / "rtm-autoresearch-1310-route.json.gz"
LOCK = "d83ee0f4d0ad72d400e5044f139fabec66f61e0186875e88a3b066cf7fdd0b41"
ORDER = [name + "_" + mode for name in study.NAMES for mode in study.MODES]


def events(path):
    pairs = list(zip(path["steps"], path["replies"], strict=True))
    assert len(set(path["steps"])) == len(pairs) == 7
    result = sorted([(s, 0, r) for s, r in pairs] + [(path["stop"], 1, path["answer"])])
    assert all(0 <= s < 64 and r in (0, 1) for s, _, r in result)
    return result


def test_pair(a, c):
    stop = 64
    valid = True
    for (t, i, r), (s, j, u) in zip(events(a), events(c), strict=True):
        if (t, i) != (s, j):
            valid = False
            stop = min(t, s)
            break
        if r != u:
            stop = t
            break
    np.testing.assert_allclose(a["joint"][:stop], c["joint"][:stop], atol=1e-10, rtol=0)
    return valid, stop


def inputs(args, h):
    first, prior, rows, err = args
    return digest(
        [
            first.tolist(),
            prior.tolist(),
            float(err),
            h.tolist(),
            [
                [
                    a.tolist(),
                    c.tolist(),
                    None if p is None else int(p),
                    None if r is None else int(r),
                ]
                for a, c, p, r in rows
            ],
        ]
    )


def prepare():
    data = b.fresh.read(study.PATH)
    original = b.fresh.read(plan.PATH)
    assert digest(data) == LOCK and digest(original) == study.choice.old.LOCK
    hashes = [None] * 128
    for idx, _, _, _, _, args, h, _ in study.choice.paths(original):
        hashes[idx] = inputs(args, h)
    assert None not in hashes and hashes[::2] == hashes[1::2]
    grid = []
    for a, c in zip(data["paths"][::2], data["paths"][1::2], strict=True):
        values = [[test_pair(a[k], c[j]) for j in ORDER] for k in ORDER]
        assert all(row[i][0] for i, row in enumerate(values))
        grid.append(values)
    return {
        "run": 1310,
        "source": LOCK,
        "inputs": hashes,
        "names": ORDER,
        "grid": np.asarray(grid, dtype=int).tolist(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc), np.asarray(doc["grid"])[..., 0].sum())
