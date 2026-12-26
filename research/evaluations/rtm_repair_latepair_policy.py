"""R7189. Fix clean and damaged decisions from late writes and neutral controls."""

import numpy as np
import rtm_repair_latepair_data as src
import rtm_repair_querybank_policy as old
import rtm_repair_widefusion_policy as wide

io, PINS, REG, base = src.io, src.PINS, src.REG, old.base
DEST = src.file(7189, "policy")
READERS = (
    *wide.READERS,
    "lateU-E",
    "lateD",
    "lateD+Ed",
    "lateD-Ed",
    "lateAgree",
    "d+ed",
    "ed",
    *(
        f"{site}+{gain}{term}"
        for site, term in (("off", "(d+ed)"), ("off", "ed"), ("off+16d", "ed"))
        for gain in base.GAINS
    ),
    "agree",
    *(f"off+{gain}agree" for gain in base.GAINS),
)
METHODS = (*old.METHODS, *(f"state/{name}" for name in READERS))
DIRECT = (*wide.DIRECT, *range(49, 68))
CLEAN = (*old.DIRECT, *(50 + i for i in DIRECT))


def direct(off, d, a):
    if (
        off.shape != (128,)
        or d.shape != (4, 128)
        or a.shape != d.shape
        or not (abs(a) <= 1).all()
        or not (abs(d) <= 1).all()
        or not np.isfinite(off).all()
    ):
        raise ValueError("Invalid direct terms")
    e = a * (1 - abs(d))
    values = np.stack(
        [
            d + e,
            e,
            *(off + g * (d + e) for g in base.GAINS),
            *(off + g * e for g in base.GAINS),
            *(off + 16 * d + g * e for g in base.GAINS),
            a,
            *(off + g * a for g in base.GAINS),
        ],
        axis=1,
    )
    return base.vote(values).astype(np.int8)


def restoration(logits, group):
    if (
        logits.shape != (44, 128, 2, 2)
        or group.shape != (128,)
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Expected 44 complete interventions")
    target = logits[
        np.where(
            (group == 2)[None, :],
            np.array([15, 6, 29, 28])[:, None],
            np.array([6, 6, 28, 28])[:, None],
        ),
        np.arange(128),
    ]
    actual = logits[40:]
    change = base.vote(base.margin(actual)) != base.vote(base.margin(target))
    return np.array([abs(actual.astype(float) - target).max(), change.sum()])


def decide(raw, labels, rows, order, variant, group, signal, drop):
    checks = restoration(raw["logits"], group)
    prefix = {k: x[:20] if x.shape[:1] == (44,) else x for k, x in raw.items()}
    values, prior, original = old.decide(
        prefix, labels, rows, order, variant, group, signal
    )
    u = rows[:4, -1]
    a = wide.retrieve(raw["hidden"], order, variant, labels[:4], np.zeros_like(u))
    e = a * (1 - abs(u))
    scores = base.margin(raw["logits"])
    ext = wide.combine(scores[0], u, e, drop)
    more = direct(scores[0], drop, a)
    internal = base.vote(scores[20:40].reshape(5, 4, 128).transpose(1, 0, 2))
    bank = np.concatenate((prior, ext, internal, more), 1).astype(np.int8)
    choice = np.concatenate((base.vote(values), bank[0])).astype(np.int8)
    return choice, bank, np.r_[original[:3], checks[0], original[3:], checks[1]]


def panel_results(data, raws):
    route = data["index"][:, :2].copy()
    h = data["historyIndex"]
    labels, _, rows = base.readers(
        data["historyExample"], data["example"], route, data["receipt"], h
    )
    signal = old.previous.strength(data["gram"], route, rows, data["beta"])
    beta = data["beta"].copy()
    beta[-4:] = 0
    drop = old.previous.strength(data["gram"], route, rows, beta)[:4]
    results = []
    for raw in raws:
        results.append(
            decide(raw, labels, rows, data["order"], h[:, 3], route[:, 0], signal, drop)
        )
    choice, bank, checks = (np.stack(x) for x in zip(*results, strict=True))
    passed = (checks[:, :4] <= 0.002).all(1) & (checks[:, 4:] == 0).all(1)
    return {
        "choice": choice,
        "bank": bank,
        "labels": labels,
        "checks": checks,
        "passed": passed,
    }


def report():
    data = io.load(src.DEST, PINS[7186])
    raws = (
        io.load(src.file(7187 + j, name), PINS[7187 + j])
        for j, name in enumerate(src.MODELS)
    )
    return {
        "run": 7189,
        "registration": REG,
        "sources": [PINS[n] for n in (7186, 7187, 7188)],
        "readers": READERS,
        "methods": METHODS,
        "direct": DIRECT,
        "cleanDirect": CLEAN,
        "layout": "50 prior clean readers plus 68 readers at clean orientation. The four-state bank has 60 direct and 8 internal readers. No ticket answer enters the choices. Checks are max absolute deviations then changed counts for original local, restore, bypass and new local/restore.",
    }, panel_results(data, raws)


if __name__ == "__main__":
    io.save(DEST, *report())
