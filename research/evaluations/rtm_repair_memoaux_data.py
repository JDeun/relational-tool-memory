"""R7641. Independent joint queries for a replication with per-tool supervision."""

import numpy as np
import rtm_repair_memojoin_data as prior

io, PINS, MODELS, WORLDS, prompt = (
    prior.io,
    prior.PINS,
    prior.MODELS,
    prior.WORLDS,
    prior.prompt,
)
REG = "fe53aa19ac6b8d3c5c8f98113afb90ef553f35c9"
SOURCES = (*prior.SOURCES, 7623)
ROWS = np.array(list(np.ndindex(64, 2, 2, 2, 2)))


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoaux-{label}.json"


DEST = file(7641, "data")


def factories():
    from rtm_repair_memoaux_order import factory as left
    from rtm_repair_memoaux_other import factory as right

    return tuple(left()) + tuple(right())


def panel(items, history, d):
    # The last archive has separate left/right and past/query axes.
    old = history + [{"runs": d["runs"].reshape(64, 2, 3)}]
    first = prior.panel(items[:32], old)
    last = prior.panel(items[32:], old + [{"runs": first[1].reshape(64, 2, 3)}])
    names, runs = (np.concatenate([a, b]) for a, b in zip(first, last, strict=True))
    if len(set(names)) != 64 or set(names).intersection(d["names"]):
        raise ValueError("Repeated task name")
    old_phi, phi = (
        np.concatenate([a, b])
        for a, b in zip(prior.encode(first[1]), prior.encode(last[1]), strict=True)
    )
    return {"names": names, "runs": runs, "testPhi": phi, "oldPhi": old_phi}


def layouts():
    i, lang, l, r, rev = ROWS.T
    train = ROWS[(l == i % 2) & (r == (i // 2) % 2)]
    live = np.flatnonzero(
        (lang == i % 2)
        & (l == (i // 2) % 2)
        & (r == (i // 4) % 2)
        & (rev == (i // 8) % 2)
    )
    np.testing.assert_array_equal(i[live], np.arange(64))
    return {
        "rows": ROWS,
        "worlds": WORLDS,
        "trainRows": train,
        "liveRows": live,
        "liveWorld": i[live] // 16,
    }


def report():
    hist = prior.past()
    d = io.load(prior.DEST, PINS[7623])
    fresh = panel(factories(), hist, d)
    return {
        "run": 7641,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Train on both R7623 development and former test calls. Evaluate 16 fresh families of four tasks with two independent tools, two languages and all option and answer flips.",
    }, dict(
        **fresh,
        **layouts(),
        general=d["general"],
        train=np.concatenate([d["train"], d["runs"]]),
        trainPhi=np.concatenate([d["trainPhi"], d["testPhi"]]),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
