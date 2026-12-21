"""R7004. Evaluate the transferred sign decoder on separate operations."""

import numpy as np
import rtm_repair_glass_score as base
import rtm_repair_transferpanel_policy as policy

src = policy.src
io, PINS = src.io, src.PINS
LOCK = "53a3af884accb33ffbf974ab4a9297244796f1192a020e6a3dcce3028d816336"
COMMIT = "51b897faeccdc19a68c25f540da0ee5fa34a0ff6"
DEST = src.file(7004, "score")


def screen(out, pair, passed):
    if (
        pair.shape != (64, 2)
        or (pair[:, 0] == pair[:, 1]).any()
        or not np.isin(pair, np.arange(8)).all()
    ):
        raise ValueError("Invalid transfer tools")
    if passed.shape != (2,) or passed.dtype.kind != "b":
        raise ValueError("Expected two physical replay gates")

    def margins(keep):
        avg = out["rate"][0, 0][..., keep].mean(-1)
        return np.stack(
            [
                avg[:, 15] - avg[:, 1],
                avg[:, 15] - np.delete(avg, [7, 8, 15], axis=1).max(-1),
                avg[:, 15] - avg[:, [4, 5, 6, 10, 11]].max(-1),
            ]
        )

    all_tickets = margins(np.ones(64, dtype=bool))
    leave = np.stack([margins((pair != i).all(1)) for i in range(8)])
    bits = out["bitRate"][0, 0].mean((2, 3))
    gain = bits[:, 15] - bits[:, 1]
    delta, gap, direct = all_tickets
    transfer = (
        passed.all()
        and (gain >= np.array([-0.001, 0.01]) - 1e-12).all()
        and (delta >= np.array([-0.001, 0.003]) - 1e-12).all()
        and (leave[:, 0] >= -1e-12).all()
    )
    unique = passed & (gap >= 0.01 - 1e-12) & (leave[:, 1].min(0) > 1e-12)
    return {
        "mean": out["rate"].mean(-1),
        "gain": gain,
        "delta": delta,
        "gap": gap,
        "direct": direct,
        "leave": leave,
        "transfer": np.asarray(transfer),
        "unique": unique,
    }


def report():
    if PINS[7003] != LOCK:
        raise ValueError("Changed transfer decisions")
    p = io.load(policy.DEST, LOCK)
    panel = io.load(src.DEST, PINS[7000])
    pair, side, lang, version = src.keys()
    np.testing.assert_array_equal(pair, panel["pair"])
    history = io.load(policy.live.DEST, PINS[6985])
    mass = io.load(base.live.DEST, PINS[6986])["mass"]
    law = io.load(base.live.old.base.echo.DEST, PINS[6926])
    out = base.evaluate(p, history, mass, side, panel["pathSign"], law["mu"])
    out.update(screen(out, pair, p["passed"]))
    out.update(side=side, lang=lang, version=version)
    return {
        "run": 7004,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6985, 6986, 7000, 7003)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": src.METHODS,
        "rules": policy.live.RULES,
        "environments": base.live.ENV,
        "layout": "R6992 with signedTransfer appended. Gain and delta compare transfer to shared on free acquisition under design. Leave by omitted tool, comparator and model. Comparators are shared, best non-diagnostic, and best no-write direct. Transfer and uniqueness are separate gates.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
