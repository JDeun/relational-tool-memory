"""R8712. Independently replay temporal visibility, policy selection and current dates."""

import numpy as np
import rtm_repair_memodaytwin_data as data
from rtm_repair_memodaystatus_check import _decode
from rtm_repair_memodaytwin_grade import recount
from rtm_repair_memodaytwin_recount import confirm
from rtm_repair_memodaytwin_service import generate


def report():
    x, obs, score = [data.read(n) for n in (8709, 8710, 8711)]
    perm = data.prior.permutation()
    public, hid = generate(data.SEED, perm)
    for k, v in public.items():
        np.testing.assert_array_equal(x[k], v)
    np.testing.assert_array_equal(x["calls"], np.array([8192, 8192]))
    np.testing.assert_array_equal(x["swap"], np.argsort(perm)[perm ^ 2])
    flags = x["flags"]
    truth = hid["truth"]
    i = np.arange(256)
    for j in range(2):
        column = flags[j, i, :, perm % 4 // 2]
        expected = np.where(
            column == (perm % 2)[:, None],
            x["offers"][j, ..., 0],
            x["offers"][j, ..., 1],
        )
        np.testing.assert_array_equal(truth[j], expected)
    wrong = x["received"] != truth
    np.testing.assert_array_equal(wrong, hid["error"])
    np.testing.assert_array_equal(wrong[0, 0], wrong[1, 0])
    np.testing.assert_array_equal(wrong[1, 0], wrong[1, 1])
    changed = x["received"] != x["offers"][None, ..., 0]
    key = flags[None] ^ changed[..., None].astype(int)
    count = (key[:, 0] != key[:, 1]).sum(-1)
    np.testing.assert_array_equal(count, x["disagreements"])
    tie = np.random.default_rng(870902).random((256, 32))
    masks = np.zeros_like(x["mask"])
    for j in range(256):
        for start in range(0, 32, 8):
            ids = range(start, start + 8)
            random = sorted(ids, key=lambda k: -tie[j, k])
            for e in range(2):
                ranked = sorted(random, key=lambda k: -count[e, j, k])
                masks[0, e, j, ranked[:2]] = True
                masks[1, e, j, random[:2]] = True
    np.testing.assert_array_equal(masks, x["mask"])
    np.testing.assert_array_equal(masks.sum(axis=(2, 3)), obs["calls"])
    alternate = x["offers"][0].sum(-1) - truth[0]
    reread = np.where(hid["recheckError"], alternate, truth[0])
    np.testing.assert_array_equal(obs["observed"], np.where(masks, reread, -1))
    for e in range(2):
        np.testing.assert_array_equal(
            score["counts"][e], np.bincount(count[e].ravel(), minlength=3)
        )
        np.testing.assert_array_equal(
            score["damaged"][e], np.bincount(count[e][wrong[e, 0]], minlength=3)
        )
        for j in (0, 1):
            mask = masks[j, e]
            old = wrong[e, 0][mask]
            new = obs["observed"][j, e][mask] != truth[0][mask]
            for k, v in (
                ("fixed", old & ~new),
                ("broken", ~old & new),
                ("wrongChecked", old),
            ):
                assert score[k][j, e] == v.sum()
    ep = data.prior.read(8703)
    locked = data.prior.read(8706)
    for j in range(2):
        confirm(
            x,
            ep,
            locked,
            data.prior.read(8704 + j),
            obs["observed"],
            obs["prediction"][j],
            j,
        )
    grid = _decode(ep).reshape(32, 4)
    target = np.empty((256, 32, 4), dtype=np.int64)
    for j, row in enumerate(target):
        flag = grid // 2 if j % 4 < 2 else grid % 2
        row[:] = np.where(
            flag == j % 2, ep["dates"][:, 0, None], ep["dates"][:, 1, None]
        )
    np.testing.assert_array_equal(target, score["target"])
    out = recount(obs["prediction"][:, :, :, :, perm.argsort()], target)
    for k, v in out.items():
        np.testing.assert_allclose(score[k], v, atol=1e-12, rtol=0)
    d = out["rate"][..., :1] - out["rate"][..., 1:]
    lo = out["interval"][..., 0]
    np.testing.assert_array_equal(
        score["gate"], (d[..., 0] >= 0.02) & (lo[..., :2] > 0).all(-1)
    )
    np.testing.assert_array_equal(
        score["unique"], ((d[..., 4:9] >= 0.02) & (lo[..., 4:9] > 0)).all(-1)
    )
    return {
        "run": 8712,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8703, 8704, 8705, 8706, 8709, 8710, 8711)],
        "layout": "Recompute true archival policy, ranked SQL access and all predictions. Test gates across both backbones and regimes.",
    }, {
        "verified": np.asarray(True),
        "adopt": score["gate"].all(axis=1),
        "unique": score["unique"].all(axis=1),
        "sql": obs["calls"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8712, "verify"), *report())
