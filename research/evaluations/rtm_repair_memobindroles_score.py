"""R8297. Decode the crossed directives only after all three methods are frozen."""

import numpy as np
import rtm_repair_memobindroles_policy as h
from rtm_repair_memobindroles_metrics import metrics

p, io, PINS = h.p, h.io, h.PINS
LOCK = "f5c459525e3dea35cfa231c025d7a4812971a214e99132dda7701784612578e5"
COMMIT = "77e0493983b19dd68595df2c33eede915e19c9e1"
DEST = p.file(8297, "score")


def reveal(v):
    from rtm_repair_memobindroles_evaltext import EVAL

    table = {s: ij for ij, s in np.ndenumerate(np.array(EVAL))}
    lang, template, order, mode = np.array([table[s] for s in v["testText"]]).T
    key = 4 * v["testIndex"] + 2 * order + mode
    np.testing.assert_array_equal(np.sort(key), np.arange(512))
    ix = np.argsort(key).reshape(128, 2, 2)
    for k in lang, template:
        np.testing.assert_array_equal(
            k[ix], np.broadcast_to(k[ix[:, 0, 0], None, None], ix.shape)
        )
    return ix, template[ix[:, 0, 0]], lang[ix[:, 0, 0]]


def arrays(x, old, h0, base, j, ix, t, lang):
    # Only the grading step can look at the true previous confirmation.
    bit = base["reply"][j, :, None, None]
    row = x["testRow"][ix[:, 0, 0]]
    np.testing.assert_array_equal(
        x["testRow"][ix], np.broadcast_to(row[:, None, None], ix.shape)
    )
    if not base["keep"][j, np.arange(128), row].all():
        raise ValueError("Observed state in score")
    target = base["target"][np.arange(128), row]
    allow = h0["allow"][j, ix]
    active = x["active"][ix, bit].argmax(-1).astype(bool)
    bare = x["base"][ix].argmax(-1).astype(bool)
    np.testing.assert_array_equal(
        x["gated"][ix, bit].argmax(-1), np.where(allow[..., 0], active, bare)
    )
    top = np.stack([x["first"][ix[:, :, 0]], x["after"][ix[:, :, 0], bit[:, :, 0]]], -1)
    kl = x["kl"][ix[:, :, 0], bit[:, :, 0]]
    return (
        allow,
        t,
        lang,
        bare,
        active,
        target,
        top,
        kl,
        h0["scope"][j, 512:],
        old["top"],
        old["kl"],
    )


def report():
    import rtm_repair_memobindablate_policy as other
    import rtm_repair_memobindraw_policy as raw

    for n, path, digest in [
        (8296, h.DEST, LOCK),
        (
            8299,
            raw.DEST,
            "7a5735c96b27efb83226d7f392aa87a5d204f7cbdd2e8256453a0d28887f2e8d",
        ),
        (
            8302,
            other.DEST,
            "ab2b0f2cf138658a64d4326b95e186443e6de7bd50942cff68050dca1c8f68a1",
        ),
    ]:
        if digest != PINS.get(n):
            raise ValueError("Missing frozen predictions")
        io.load(path, digest)
    v = io.load(p.DEST, PINS[8293])
    gate = io.load(h.DEST, LOCK)
    base = io.load(p.p.file(8276, "score"), PINS[8276])
    ix, t, lang = reveal(v)
    data = [arrays(*h.load(j), gate, base, j, ix, t, lang) for j in range(2)]
    z = h.stack([metrics(*item) for item in data])
    z.update(
        ix=ix,
        template=t,
        language=lang,
        active=np.stack([r[4][:, :, 1] for r in data]),
        target=np.stack([r[5] for r in data]),
    )
    return {
        "run": 8297,
        "registration": p.REG,
        "sources": [
            PINS[n] for n in (8273, 8274, 8276, 8293, 8294, 8295, 8296, 8299, 8302)
        ],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Counts per gate: permit, revoke, paired success out of 256, then both orders out of 128.",
    }, z


if __name__ == "__main__":
    io.save(DEST, *report())
