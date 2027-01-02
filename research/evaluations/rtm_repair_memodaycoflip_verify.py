"""R8716. Recount other-account contradictions and independently replay every path."""

import numpy as np
import rtm_repair_memodaycoflip_data as data
from rtm_repair_memodaycoflip_recount import confirm
from rtm_repair_memodaystatus_check import _decode
from rtm_repair_memodaytwin_grade import recount
from rtm_repair_memodaytwin_service import generate


def report():
    x, obs, score = [data.read(n) for n in (8713, 8714, 8715)]
    perm = data.prior.permutation()
    public, hid = generate(871301, perm)
    for k in ("flags", "offers", "calls"):
        np.testing.assert_array_equal(x[k], public[k])
    np.testing.assert_array_equal(x["swap"], perm.argsort()[perm ^ 2])
    np.testing.assert_array_equal(x["received"][:2], public["received"])
    u = np.random.default_rng(871303).random((256, 32))
    for e, threshold in enumerate((0.0, 1.0, 0.5, 0.9)):
        raw = x["received"][e]
        np.testing.assert_array_equal(raw[0], public["received"][0, 0])
        np.testing.assert_array_equal(
            raw[1],
            np.where(u < threshold, public["received"][1, 1], public["received"][0, 1]),
        )
    wrong = x["received"] != hid["truth"]
    # A simultaneous reversal of both historical status flags cannot
    # change which of the two subjects is consistent.
    flags = x["flags"]
    past = flags.astype(int) @ np.array([2, 1])
    direction = past ^ (3 * (x["received"] == x["offers"][None, ..., 1]))
    diff = direction[:, 0] ^ direction[:, 1]
    for j in range(32):
        others = np.delete(diff, j, axis=-1)
        np.testing.assert_array_equal(x["coupled"][:, :, j], (others == 3).sum(-1) < 2)
    for e in (0, 1, 2, 3):
        np.testing.assert_equal(int(x["coupled"][e].sum()), int(score["coupled"][e]))
    if (diff[1] == 3).any() or not wrong[1, 0].any():
        raise AssertionError("Common error must preserve the relative signal")
    noise = np.random.default_rng(871302).random((256, 32))
    mismatch = np.array([0, 1, 1, 2])[diff]
    priority = np.broadcast_to(noise, mismatch.shape)
    mask = np.empty_like(x["mask"])
    for i, rank in enumerate((mismatch + priority, priority)):
        # Exactly two largest priorities in each group of eight.
        z = rank.reshape(-1, 8)
        ranks = (z[:, :, None] < z[:, None, :]).sum(-1)
        mask[i] = (ranks < 2).reshape(rank.shape)
    np.testing.assert_array_equal(mask, x["mask"])
    np.testing.assert_array_equal(obs["calls"], np.full((2, 4), 2048))
    other = x["offers"][0].sum(-1) - hid["truth"][0]
    reply = np.where(hid["recheckError"], other, hid["truth"][0])
    np.testing.assert_array_equal(obs["observed"], np.where(mask, reply, -1))
    changed = mask[0] & (wrong[:, 0] != hid["recheckError"])
    np.testing.assert_array_equal(score["changed"], changed.sum((1, 2)))
    np.testing.assert_array_equal(
        score["coflipped"], (changed & x["coupled"]).sum((1, 2))
    )
    ep, lock = data.prior.read(8703), data.prior.read(8706)
    for i in range(2):
        confirm(
            x,
            ep,
            lock,
            data.prior.read(8704 + i),
            obs["observed"],
            obs["prediction"][i],
            i,
        )
    grid = _decode(ep).reshape(32, 4)
    trial = np.stack([grid // 2 != 0, grid // 2 != 1, grid % 2 != 0, grid % 2 != 1])
    target = np.tile(
        np.where(trial, ep["dates"][:, 1, None], ep["dates"][:, 0, None]), (64, 1, 1)
    )
    np.testing.assert_array_equal(target, score["target"])
    for j in (0, 2):
        panel = obs["prediction"][:, :, :, j : j + 2, perm.argsort()]
        calc = recount(panel, target)
        for k, v in calc.items():
            np.testing.assert_allclose(score[k][:, j : j + 2], v, rtol=0, atol=1e-12)
    gap = score["rate"][..., :1] - score["rate"][..., 1:]
    lower = score["interval"][..., 0]
    passed = (gap[:, 1, 0] >= 0.01) & (lower[:, 1, 0] > 0)
    for e in (0, 2, 3):
        passed &= lower[:, e, 0] > -0.01
    np.testing.assert_array_equal(score["gate"], passed)
    np.testing.assert_array_equal(
        score["random"],
        (gap[..., 1] >= 0.02) & (lower[..., 1] > 0) & (lower[..., 3] > 0),
    )
    np.testing.assert_array_equal(
        score["unique"], (gap[..., 4:9] >= 0.02).all(-1) & (lower[..., 4:9] > 0).all(-1)
    )
    return {
        "run": 8716,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8703, 8704, 8705, 8706, 8713, 8714, 8715)],
        "layout": "Independent environment mixing, leave-one-account-out coupling, priority ranks, prediction, performance and criterion replay.",
    }, {
        "verified": np.asarray(True),
        "gain": passed,
        "random": score["random"].all(1),
        "unique": score["unique"].all(1),
    }


if __name__ == "__main__":
    data.io.save(data.file(8716, "verify"), *report())
