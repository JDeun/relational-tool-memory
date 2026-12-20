"""R5896. Spend at most three probes without using target operations or latent causes."""

import numpy as np
import rtm_priority_observe as obs

base = obs.ext.base
io = obs.io
DEST = base.data.prior.file(5896, "priority-plan")
ARMS = base.ARMS[:4] + ("tanhExternal",)
RULES = (
    "separate",
    "posterior",
    "repeat",
    "randomConflict",
    "keep",
    "copyAlert",
    "ignoreAlert",
)
PRICE = 0.04
CAP = 3


def prepare(p, grid, q):
    # One score for the historical orientation. The other is its complement.
    if (
        p.shape != (2, 5, 12, 4)
        or not ((p >= 0) & (p <= 1)).all()
        or grid.shape != (4096, 12)
        or not np.isin(grid, [0, 1]).all()
        or not np.allclose(q, [0.1, 0.5])
    ):
        raise ValueError("Unexpected inputs")
    grid = grid.astype(int)
    rates = q[grid]
    power = np.sum((2 * p - 1) ** 2, axis=-1)
    value = (rates * (1 - rates)) * power[:, :, None, :]
    order = np.argsort(-value, axis=-1, kind="stable")
    choose = np.zeros_like(value, dtype=bool)
    np.put_along_axis(choose, order[..., :CAP], True, axis=-1)
    choose &= value > PRICE
    rank = np.random.default_rng(589501).permutation(12)
    uniform = np.zeros_like(grid, dtype=bool)
    keys = np.where(grid == 1, rank, 12 + rank)
    np.put_along_axis(uniform, keys.argsort(axis=-1)[:, :CAP], True, axis=-1)
    uniform &= grid.astype(bool)
    mask = np.zeros((2, 5, len(RULES), len(grid), 12), bool)
    mask[:, :, [0, 2]] = choose[:, :, None]
    mask[:, :, 3] = uniform
    if mask.sum(-1).max() > CAP:
        raise ValueError("Probe cap")
    # This union is for measuring distinct potential outcomes. No individual
    # policy observes a response outside its own paid mask.
    union = mask.any((0, 1, 3))
    request = np.stack([union[0] | union[3], union[2]])
    # Map the observable bit to a forecast without access to the hidden cause.
    rate = np.stack([q, q, q, q, [0, 0], [0, 1], [0.25, 0.25]])
    initial = (
        rate[:, :, None, None]
        + (1 - 2 * rate[:, :, None, None]) * p[:, :, None, None, :, :]
    )
    response = np.stack([p, 1 - p], axis=2)
    return {
        "p": p,
        "power": power,
        "rank": rank,
        "mask": mask,
        "request": request,
        "rate": rate,
        "initial": initial,
        "response": response,
    }


def report():
    pin = base.locks.PINS
    first = io.load(base.DEST, pin[5890])
    extra = io.load(obs.ext.DEST, pin[5893])
    observed = io.load(obs.DEST, pin[5895])
    prob = np.concatenate([first["prob"][:, :4], extra["prob"][:, 1:]], axis=1)
    np.testing.assert_array_equal(prob[:, :, 1], 1 - prob[:, :, 0])
    v = prepare(prob[:, :, 0].reshape(2, 5, 12, 4), observed["grid"], observed["q"])
    return {
        "run": 5896,
        "registration": obs.REG,
        "models": base.primary.MODELS,
        "arms": ARMS,
        "rules": RULES,
        "sources": [pin[n] for n in (5890, 5893, 5895)],
        "axes": "mask: model,reader,rule,alert pattern,tool. initial: model,reader,rule,observed bit,tool,question. response: model,reader,isolated reply,tool,question.",
    }, v


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
