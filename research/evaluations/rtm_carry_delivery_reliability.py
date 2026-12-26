"""R2012. Choose a posterior to recalibrate by conditional tool variance."""

import numpy as np
import rtm_carry_delivery_endpoint_score as endpoint
import torch

model = endpoint.model
train = model.train
data = model.data
sha = model.sha
PATH = model.PATH.with_name("rtm-autoresearch-2012-reliability.npz")


def select(x, p, slots, s):
    live = slots != 0
    z, a, b = s.T
    assert np.all((z > 0) & (z < 1))
    np.testing.assert_allclose(
        a + z * (b - a),
        np.broadcast_to(p[..., 0, None], live.shape)[live],
        rtol=0,
        atol=2e-12,
    )
    score = np.full(slots.shape, -1.0)
    score[live] = z * (1 - z) * (b - a) ** 2
    ix = np.where(score.max(-1) >= 0)
    choose = (*ix, score.argmax(-1)[ix])
    loc = np.zeros(slots.shape[:-1], np.uint8)
    loc[ix] = slots[choose]
    assert np.all(loc[ix] > 0)
    terms = np.zeros((*slots.shape, 3))
    terms[live] = s
    state = np.zeros((*loc.shape, 3))
    state[ix] = terms[choose]
    state[..., 1:][loc == 0] = p[..., 0][loc == 0, None]
    state[..., 0][loc == 0] = 0.5
    inp = np.zeros((*loc.shape, 2, 8))
    inp[ix] = x[choose]
    u = inp[..., 1, :]
    z, a, b = np.moveaxis(state, -1, 0)
    u[..., 0] = p[..., 0]
    u[..., 1] = b - a
    u[..., 2] = z
    inp[loc == 0] = 0
    np.testing.assert_allclose(a + z * (b - a), p[..., 0], rtol=0, atol=2e-12)
    return {"x": inp, "slot": loc, "state": state, "keep": p[..., 0]}


def training(values, base, x, slots, paths):
    valid = slots != 0
    i, u, t, _ = np.where(valid)
    candidate = slots[valid].astype(int) - 1
    loc = candidate - np.rint(8 * x[valid][:, 1, 5]).astype(int)
    assert np.all((loc >= 0) & (loc < 8))
    bit = x[valid][:, 1, 4].astype(int)
    words = base["original"][i] ^ paths[i, u]
    np.testing.assert_array_equal(bit, data.run.MASKS[paths[i, u], loc])
    ts = base["steps"]
    counts = 2 ** (ts[:, :, None] <= np.arange(64)).sum(1)
    starts = base["offsets"][: len(ts), None] + counts.cumsum(1) - counts
    out = model.posterior(
        values, starts[i, t], counts[i, t], words, loc, bit, candidate
    )
    np.testing.assert_allclose(out[:, 4], x[valid][:, 1, 3], rtol=0, atol=2e-12)
    return out[:, :3]


def prepare():
    assert sha(train.source.PATH) == train.LOCK and sha(model.PATH) == endpoint.LOCK
    values, base, y = data.data.training()
    with np.load(train.source.PATH, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["y"], y)
        slots, x, p = f["sel"], f["x"], f["prob"]
        np.testing.assert_array_equal(f["paths"], data.sample(128, 199601))
        s = training(values, base, x, slots, f["paths"])
        doc = select(x, p, slots, s)
        test_slots = f["test_sel"]
        test_x = f["test_x"]
        q = f["test_prob"]
        np.testing.assert_array_equal(f["test_paths"], data.sample(384, 199602))
    del values, base
    saved = model.prepare()
    with np.load(model.PATH, allow_pickle=False) as f:
        for k, v in saved.items():
            np.testing.assert_array_equal(f[k], v)
    held = np.column_stack([saved["scores"][-1][test_slots != 0], saved["conditional"]])
    test = select(test_x, q, test_slots, held)
    doc.update({"test_" + k: v for k, v in test.items()})
    doc.update(source=np.array(train.LOCK), posterior=np.array(endpoint.LOCK))
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    data.data.save(PATH, doc)
    for k in ("slot", "test_slot"):
        print(k, np.count_nonzero(doc[k]))
