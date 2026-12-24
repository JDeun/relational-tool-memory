"""R9659. Freeze graded trust and matched hard directions before opening outcomes."""

import numpy as np
import rtm_repair_memodaytrustscale_data as m


def choose(old, independent, joint, primary):
    if (
        old.shape != (len(old), 32)
        or not np.isin(old, (-1, 1)).all()
        or primary.shape != (len(old), 3, 2, 4, 32)
        or primary.dtype != np.uint8
        or primary.max() > 8
        or any(
            p.shape != primary.shape or not ((0 <= p) & (p <= 1)).all()
            for p in (joint, independent)
        )
    ):
        raise ValueError("Expected aligned evidence probabilities and bank")
    h = old[:, None, None, None, :]
    signed = h * (1 - 2 * joint)
    d = np.sign(signed)
    scaled = np.rint(4 * signed)
    values = np.stack(
        [
            scaled,
            2 * d,
            4 * d,
            np.rint(4 * h * (1 - 2 * independent)),
            2 * ((primary % 3).astype(int) - 1),
            -scaled,
        ]
    )
    return ((primary // 3) * 9 + 4 + values).astype(np.uint8)


def report():
    bank = m.prev.read(9649)
    policy = m.prev.read(9650)
    levels = choose(
        bank["old"], bank["prob"][..., 4, :], policy["p"], policy["indices"][0]
    )
    x = np.arange(32)
    plan = levels[0, 0, 1, x // 16, 1, x]
    rng = np.random.default_rng(966501)
    return m.meta(
        9659,
        [9649, 9650],
        "Bank*9 + tick. Tick 0..8 represents -2..2 in half steps. Joint adaptive, joint sign, joint double, independent adaptive, independent sign, reversed adaptive. No target joins.",
        seed=966501,
    ), {
        "indices": levels,
        "cause": plan // 9,
        "tick": plan % 9,
        "order": np.stack([rng.permutation(7) for _ in x]),
    }


if __name__ == "__main__":
    m.io.save(m.file(9659, "policy"), *report())
