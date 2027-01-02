"""R8632. Reconstruct selection with stable pairwise ranks and verify error bounds."""

import numpy as np
import rtm_repair_memodayrefer_data as data
from rtm_repair_memodaycontext_recount import _recover
from rtm_repair_memodayrefer_grade import recount
from rtm_repair_memodayteach_text import bank


def ordered(raw, score):
    x = score[0, 0]
    diff = raw["logits"][:, :, :, 0] - raw["logits"][:, :, :, 1]
    margin = diff[:, 0] - diff[:, 1]
    priorities = (
        abs(margin),
        abs(x[:, :3].T),
        abs(x[:, :3].T),
        np.broadcast_to(np.random.default_rng(863003).random(256), (3, 256)),
        np.broadcast_to(abs(x[:, 3]), (3, 256)),
        -abs(x[:, 4:] - x[:, 3, None]).T,
    )
    v = np.stack(priorities, axis=1).reshape(3, 6, 32, 8)
    diff = v[..., None, :] - v[..., None]
    prior = np.arange(8) < np.arange(8)[:, None]
    selected = ((diff < 0) | ((diff == 0) & prior)).sum(-1) < 2
    masks = np.zeros((3, 10, 256), bool)
    masks[:, :6] = selected.reshape(3, 6, 256)
    masks[:, 7] = masks[:, 0]
    masks[:, 8:] = True
    dis = ((margin >= 0) != (x[:, :3].T >= 0)).sum(1)
    return masks, dis


def report():
    public, episodes, ref = [data.prior.read(n) for n in (8623, 8624, 8627)]
    locked, score = data.read(8630), data.read(8631)
    number = {s: i for i, s in enumerate(bank())}
    ids = np.array([number[s] for s in public["prompts"]])
    test = _recover(episodes, "test")
    target = test.T[np.isin(ids % 4, (1, 2)).astype(int)]
    for j in range(2):
        mask, dis = ordered(data.prior.read(8625 + j), ref["score"][j])
        np.testing.assert_array_equal(dis, score["signDisagreements"][j])
        np.testing.assert_array_equal(mask, locked["mask"][j])
        for i in range(10):
            a, b = (3, 17) if i in (2, 7, 9) else (0, 16)
            result = ref["prediction"][j, :, a].copy()
            chosen = mask[:, i]
            result[chosen] = ref["prediction"][j, :, b][chosen]
            np.testing.assert_array_equal(result, locked["prediction"][j, :, i])
        swapped = np.count_nonzero(mask[:, 1] & ~mask[:, 0], axis=1)
        np.testing.assert_array_equal(swapped, score["replaced"][j])
        assert score["upper"][j] == swapped.sum() / 384
        a, b = locked["prediction"][j, :, :2].swapaxes(0, 1)
        for k, x in (
            ("fixed", (b != target) & (a == target)),
            ("broken", (a != target) & (b == target)),
            ("affected", a != b),
        ):
            np.testing.assert_array_equal(np.count_nonzero(x, axis=(1, 2)), score[k][j])
    rebuilt = recount(locked["prediction"], test, ids)
    for k, x in rebuilt.items():
        np.testing.assert_allclose(x, score[k], rtol=0, atol=1e-11, err_msg=k)
    change = rebuilt["delta"][:, :, 0]
    np.testing.assert_allclose(
        change[:, 0],
        (score["fixed"] - score["broken"]).sum(1) / 24576,
        atol=1e-12,
        rtol=0,
    )
    bounds = np.stack([score["upper"], np.minimum(1, 2 * score["upper"])], axis=1)
    assert (np.abs(change) <= bounds + 1e-12).all()
    rank = rebuilt["passed"][:, :, 0].all(1)
    np.testing.assert_array_equal(rank, score["ranking"])
    return {
        "run": 8632,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8623, 8624, 8625, 8626, 8627, 8630, 8631)],
        "layout": "Identical endpoint decisions outside mask disagreements. Individual changes bounded by differing positions; at most one policy pair affected per changed position.",
    }, {
        "bounds": bounds,
        "ranking": rank,
        "eligible": rebuilt["eligible"],
        "changes": change,
    }


if __name__ == "__main__":
    data.io.save(data.file(8632, "verify"), *report())
