"""R8179. Transfer uncertain service changes to frozen bilingual decisions."""

import numpy as np
import rtm_repair_memofollow_data as source
import rtm_repair_memolinkfeedback_policy as previous
from rtm_repair_memodriftprobe_filter import _BITS, _map
from rtm_repair_memolinkexpand_filter import _current, _maps

io, PINS = source.io, source.PINS
REG = "38f501763f8cd7d0923cf204f2b45b09f1129adf"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memofollowuse-{label}.json"


DEST = file(8179, "policy")


def beliefs(h, nxt):
    step = h["probe"][:, :, 2]
    answer = h["answer"][:, :, 2]
    valid = (step[..., None] >= 4) | (_BITS[step % 2] == answer[..., None])
    state = h["prob"][:, None] * valid
    if (state.sum(-1) <= 0).any():
        raise ValueError("Impossible state")
    maps = _maps(h["posterior"])
    now = _current(state / state.sum(-1, keepdims=True), maps)
    future = maps[np.arange(len(nxt)), :, nxt, :]
    joint = np.stack((now, future), axis=1)
    np.testing.assert_allclose(joint.sum(-1), 1, rtol=0, atol=1e-12)
    point = _map(joint)
    np.testing.assert_array_equal(point[:, 0], h["current"])
    np.testing.assert_array_equal(
        point[:, 1], h["future"][np.arange(len(nxt)), :, nxt - 1]
    )
    grid = joint.reshape(*joint.shape[:-1], 2, 2)
    independent = (grid.sum(-1, keepdims=True) * grid.sum(-2, keepdims=True)).reshape(
        joint.shape
    )
    return np.stack((np.eye(4)[point], independent, joint), axis=-2)


def ordering(bits):
    a, b, c, d, q = np.moveaxis(bits, 2, 0)
    pos = 4 * q + 2 * (a ^ b) + (c ^ d)
    order = np.argsort(pos, axis=1)
    if not (np.take_along_axis(pos, order, axis=1) == np.arange(8)).all():
        raise ValueError("Incomplete service changes")
    return order


def decisions(actions, order, index, mass):
    table = np.take_along_axis(actions, order[None, :, :, None], axis=2).reshape(
        2, 128, 2, 4, -1
    )
    picks = np.empty((2, len(index), 2, 2, 6, 3, table.shape[-1]), bool)
    for i in range(0, len(index), 128):
        part = slice(i, i + 128)
        p = np.einsum(
            "itpds,miqsr->mitqpdr", mass[part], table[:, index[part]], optimize=True
        )
        picks[:, part] = p > 0.5 + 1e-12
    return picks


def report():
    d = source.public(io.load(source.DEST, PINS[8167]))
    a = io.load(source.file(8170, "policy"), PINS[8170])["actions"]
    h = io.load(previous.DEST, PINS[8176])
    nxt = previous.old.future(previous.SEED)
    rng = np.random.default_rng(817901)
    index = np.concatenate([rng.permutation(128) for _ in range(64)])
    mass = beliefs(h, nxt)
    answers = decisions(a, ordering(d["bits"][128:]), index, mass)
    return {
        "run": 8179,
        "registration": REG,
        "sources": [PINS[i] for i in (8167, 8170, 8176)],
        "layout": "Frozen downstream actions under estimated changes. Dimensions are model, case, time, amount, policy, state distribution and decoder. No target labels or true rule codes.",
    }, {"index": index, "nextState": nxt, "mass": mass, "answers": answers}


if __name__ == "__main__":
    io.save(DEST, *report())
