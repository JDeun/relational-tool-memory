"""R8266. Spend one check on a distinctive historical match or on the current job."""

import numpy as np
import rtm_repair_memodiscount_data as p
import rtm_repair_memostaleone_policy as stale
from rtm_repair_memoauditroute_policy import READERS, before
from rtm_repair_memodispute_features import beliefs
from rtm_repair_memofollow_direct import _canonical, _unit

io, PINS = p.io, p.PINS
REG = "be9cab8a016455b5d2656a2c636338656644edcb"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoauditwhich-{label}.json"


DEST = file(8266, "policy")


def prepare(d, emb, index, choice):
    unit = _unit(emb.astype(float))
    unit -= unit[:128].mean(0)
    unit[np.linalg.norm(unit, axis=1) <= 1e-12] = 0
    centered = _unit(unit)
    sim = centered[128:] @ centered[:128].T
    pair = np.sort(sim, axis=1)[:, -2:]
    gap = 16 * (pair[:, 1] - pair[:, 0])
    np.testing.assert_array_equal(index, (sim >= pair[:, 1:] - 1e-12).argmax(1))
    labels, _ = _canonical(d["bits"], d["train"])
    stored = labels[index, choice] > 0

    def blank(train):
        v = beliefs(emb, d["bits"], train)
        return before(
            {"bits": d["bits"], "train": train},
            {"emb": emb, "nearest": v["nearest"], "coeff": v["coeff"]},
        )

    clean = blank(d["train"])
    staleBlank = np.empty_like(clean)
    for rec in np.unique(index):
        train = d["train"].copy()
        train[rec] = 1 - train[rec]
        staleBlank[index == rec] = blank(train)[index == rec]
    return gap, stored, clean, staleBlank


def report():
    d = io.load(p.DEST, PINS[8254])
    h = io.load(p.file(8257, "policy"), PINS[8257])
    s = io.load(stale.DEST, PINS[8260])
    inputs = [
        io.load(p.file(n, name), PINS[n]) for n, name in enumerate(p.MODELS, 8255)
    ]
    gap, stored, clean, flipped = (
        np.stack(col)
        for col in zip(
            *(
                prepare(d, x["emb"], s["index"][j], h["choice"][j])
                for j, x in enumerate(inputs)
            ),
            strict=True,
        )
    )
    # clean and altered no-current-check paths. A historical mismatch exchanges them.
    a = h["actions"]
    b = s["actions"]
    past0 = np.concatenate((a[:, :, 0, :, 7:9], clean), axis=-1)
    past1 = np.concatenate((b[:, :, 0, :, 1:2], a[:, :, 0, :, 8:9], flipped), axis=-1)
    current0 = np.concatenate((a[..., :1], a[..., 8:]), axis=-1)
    current1 = np.concatenate((b[..., :1], a[..., 8:9], b[..., 6:]), axis=-1)
    return {
        "run": 8266,
        "registration": REG,
        "sources": [PINS[n] for n in (8254, 8255, 8256, 8257, 8260)],
        "readers": READERS,
        "layout": "Query priority uses only the gap between two distinct historical cases. For a past check select the corrected or unaltered no-current-report pathway. No present reply enters those paths.",
    }, {
        "gap": gap,
        "audit": gap >= 1,
        "stored": np.stack((stored, ~stored)),
        "past": np.stack((past0, past1)),
        "current": np.stack((current0, current1)),
        "index": s["index"],
        "choice": h["choice"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
