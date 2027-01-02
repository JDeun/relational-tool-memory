"""R7034. Partition the short-prompt effect into evidence and role changes."""

import numpy as np
import rtm_repair_channelpilot_score as history
import rtm_repair_plainbind_policy as policy

src, reader = policy.src, policy.reader
io, PINS = src.io, src.PINS
DEST = src.file(7034, "score")
LOCK = "4afe36e7381cae1c23b9bee1dc4b8ab49e9e527c0d3e58daff439e8e662d6282"
COMMIT = "ecbdcbd241f3b348a9898ec97923ea2ddf754130"
DIFFS = ("original", "blank", "direct", "originalDirect", "transport", "role")


def compare(rate, baseline, pair, passed):
    def margins(mask):
        now = rate[..., mask].mean((0, -1))
        old = baseline[..., mask].mean((0, -1))
        shared = now[:, :, 7]
        values = np.stack(
            [
                shared - old[:, :, 7],
                shared - now[:, :, 9],
                shared - now[:, :, reader.DIRECT].max(-1),
                shared - old[:, :, reader.DIRECT].max(-1),
                shared - now[:, :, 14],
                now[:, :, 14] - now[:, :, 9],
            ],
            axis=1,
        )
        np.testing.assert_allclose(
            values[:, 1], values[:, 4] + values[:, 5], atol=1e-14, rtol=0
        )
        return values

    delta = margins(np.ones(64, bool))
    leave = np.stack([margins((pair != j).all(1))[2] for j in range(8)])
    passes = (delta[2, 0] >= 0.005 - 1e-12) & (leave[:, 0] > 1e-12).all(0) & passed
    unique = (
        (delta[2, 1:4] >= 0.01 - 1e-12).all(0)
        & (leave[:, 1:4] > 1e-12).all((0, 1))
        & passed
    )
    return {"delta": delta, "leave": leave, "improved": passes, "unique": unique}


def report():
    if PINS[7033] != LOCK:
        raise ValueError("Unexpected decisions")
    p = io.load(policy.DEST, LOCK)
    original = io.load(history.DEST, PINS[7028])
    old = io.load(policy.original.DEST, PINS[7027])
    np.testing.assert_array_equal(p["grid"], old["grid"])
    data = io.load(src.DEST, PINS[7030])
    pair, side, *_ = src.parent.keys()
    np.testing.assert_array_equal(pair, data["pair"])
    base = policy.original.prior.live.old.base
    law = io.load(base.echo.DEST, PINS[6926])
    hit = base.ticket(p["choice"], side, data["pathSign"], law["mu"])
    rate = np.einsum("wpdg,gdbmt->wpbmt", original["joint"], hit)
    mix = np.einsum("wrp,wpbmt->wrbmt", original["weights"], rate)
    out = compare(mix, original["mixRate"], pair, p["passed"])
    out.update(rate=rate, mixRate=mix, mean=mix.mean((0, -1)))
    return {
        "run": 7034,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 7027, 7028, 7030, 7033)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": reader.METHODS,
        "rules": history.RULES,
        "contrasts": DIFFS,
        "layout": "R7028 rate and mixRate with new choices only. Mean over both worlds and tickets. Delta by pilot condition, contrast, model. Leave omits one operation from both candidates at a time for the stable pilot. Transport compares 7 to 14, role compares 14 to 9.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
