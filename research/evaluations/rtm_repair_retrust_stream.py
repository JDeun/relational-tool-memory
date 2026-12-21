"""R6688. Paired observations and one random source audit every two requests."""

import numpy as np

SEED = 668801
PATHS = 32
LENGTH = 720
SCENARIOS = ("stable", "recovery", "exchange", "FRF")


def simulate(d, v):
    """Return four coupled worlds. Only selected and reply enter the filter."""
    mass = np.asarray(d["mass"], dtype=float)
    reverse = np.asarray(v["reverse"])
    sign = np.sign(np.asarray(v["part"]).sum(-1))
    if (
        mass.shape != (2, len(sign))
        or reverse.shape != sign.shape
        or (mass[:, sign == 0] > 0).any()
    ):
        raise ValueError("Invalid population or ambiguous direction")
    np.testing.assert_allclose(mass, mass[:, reverse], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(sign[reverse], -sign)
    rng = np.random.default_rng(SEED)

    def draw():
        return np.stack(
            [rng.choice(len(p), (PATHS, LENGTH, 2), p=p / p.sum()) for p in mass]
        )

    # Keep the observed record fixed even under substitution. A new independent
    # clean record from the same population may point in the same direction.
    observed = draw()
    substitute = draw()
    shape = observed.shape[:-1]
    ticket = np.argsort(rng.random((2, PATHS, 15, 48)), axis=-1).reshape(shape)
    noise = rng.random(observed.shape)
    offered = (
        rng.integers(2, size=(2, PATHS, LENGTH // 2, 1)) == np.arange(2)
    ).reshape(shape)
    selected = np.where(offered, rng.integers(2, size=shape), -1).astype(np.int8)

    # Rates are in (focal, other) order before swapping on odd paths.
    rates = np.empty((4, LENGTH, 2))
    rates[0] = (0.02, 0.07)
    rates[1] = (0.03, 0.08)
    rates[1, 240:480] = (0.91, 0.08)
    rates[2] = np.array([[0.86, 0.06], [0.06, 0.86]])[(np.arange(LENGTH) // 90) % 2]
    rates[3] = (0.88, 0.12)
    by_path = np.where(
        np.arange(PATHS)[None, :, None, None] % 2 == 0,
        rates[:, None],
        rates[:, None, :, ::-1],
    )
    event = noise[None] < by_path[:, None]
    clean = np.where(event, reverse[observed], observed)
    clean[3, :, :, 240:480] = np.where(
        event[3, :, :, 240:480], substitute[:, :, 240:480], observed[:, :, 240:480]
    )
    damage = sign[clean] != sign[observed]

    def shared(a):
        return np.repeat(a[None], len(SCENARIOS), axis=0)

    selected = shared(selected)
    reply = np.full_like(selected, -1)
    paid = np.nonzero(selected >= 0)
    reply[paid] = damage[(*paid, selected[paid])]
    return {
        "observed": shared(observed.astype(np.int32)),
        "clean": clean.astype(np.int32),
        "damage": damage,
        "selected": selected,
        "reply": reply,
        "ticket": shared(ticket.astype(np.int8)),
    }
