"""R6693. New drift schedules for transfer into the frozen internal write."""

import numpy as np
import rtm_repair_retrust_search as search

REG = "782f824b756dfbe448140b5f2b8c7454c5c5401f"
io = search.io
PINS = search.PINS
SEED = 669301
NAMES = ("stable", "recovery", "exchange", "RFR")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-retime-{label}.json"


DEST = file(6693, "stream")


def rates():
    t = np.arange(720)
    out = np.empty((4, len(t), 2))
    out[0] = (0.05, 0.03)
    out[1] = (0.05, 0.09)
    out[1, 183:459, 0] = 0.79
    out[2] = np.where(((t // 73) % 2)[:, None] == np.arange(2), 0.76, 0.09)
    out[3] = (0.83, 0.06)
    return np.where(
        (np.arange(32) % 2)[None, :, None, None] == 0,
        out[:, None],
        out[:, None, :, ::-1],
    )


def stream(dist, v):
    rng = np.random.default_rng(SEED)
    mass = dist["mass"]
    reverse = v["reverse"]
    sign = np.sign(v["part"].sum(-1))
    np.testing.assert_allclose(mass, mass[:, reverse], atol=1.0e-14, rtol=0)
    np.testing.assert_array_equal(sign[reverse], -sign)
    if (mass[:, sign == 0] > 0).any():
        raise ValueError("Zero direction")

    def draw():
        return np.stack(
            [rng.choice(len(p), (32, 720, 2), p=p / p.sum()) for p in mass]
        ).astype(np.int16)

    seen = draw()
    fresh = draw()
    uniform = rng.random(seen.shape)
    event = uniform[None] < rates()[:, None]
    clean = np.where(event, reverse[seen], seen).astype(np.int16)
    replace = np.ones(720, bool)
    replace[209:505] = False
    redrawn = np.where(event[3], fresh, seen)
    clean[3] = np.where(replace[None, None, :, None], redrawn, clean[3])
    ticket = (
        np.argsort(rng.random((2, 32, 15, 48)), axis=-1)
        .reshape(2, 32, 720)
        .astype(np.int8)
    )
    offer = (rng.integers(2, size=(2, 32, 360, 1)) == np.arange(2)).reshape(
        ticket.shape
    )
    sel = np.where(offer, rng.integers(2, size=ticket.shape), -1).astype(np.int8)
    damage = sign[clean] != sign[seen]
    selected = np.broadcast_to(sel, clean.shape[:-1]).copy()
    reply = np.take_along_axis(damage, selected.clip(min=0)[..., None], -1)[
        ..., 0
    ].astype(np.int8)
    reply[selected < 0] = -1
    return {
        "observed": seen,
        "ticket": ticket,
        "selected": selected,
        "reply": reply,
        "clean": clean,
        "damage": damage,
        "replace": replace,
    }


def report():
    def old(n, key):
        return io.load(
            io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{key}.json", PINS[n]
        )

    if not io.load(search.file(6692, "decision"), PINS[6692])["keep"].item():
        raise ValueError("No candidate")
    result = stream(old(6441, "source-mass"), old(6412, "reweight-channel"))
    return {
        "run": 6693,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[k] for k in (6412, 6441, 6692)],
        "scenarios": NAMES,
        "layout": "Shared observed records and tickets by group, path, step. Four different schedules of corruption, same acquisition positions. Hidden clean records and damage for the scorer only.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
