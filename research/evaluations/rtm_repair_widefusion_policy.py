"""R7183. Give direct controls the same neutral marker states and episode evidence."""

import numpy as np
import rtm_repair_querytrust_policy as prior

io, PINS, panel = prior.io, prior.PINS, prior.panel
REG = "5e4e55c45022e05bc15ce0291df47b3afd62e09e"
GAINS = panel.base.GAINS
READERS = (
    *prior.READERS,
    "episode",
    "u+e",
    *(
        f"{site}+{g}{term}"
        for site, term in (("off", "e"), ("off", "(u+e)"), ("off+4u", "e"))
        for g in GAINS
    ),
    "noCosine",
    *(f"off+{g}noCosine" for g in GAINS),
)
DIRECT = (*range(1, 23), *range(25, 44))


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-widefusion-{label}.json"


DEST = file(7183, "policy")


def retrieve(hidden, order, variants, labels, u):
    if (
        hidden.shape[:3] != (128, 2, 5)
        or hidden.ndim != 4
        or order.shape != (128, 4)
        or labels.shape != (4, 64)
        or variants.shape != (64,)
        or u.shape != (4, 128)
        or not np.isin(labels, (-1, 1)).all()
        or not np.isin(variants, (0, 1)).all()
        or not np.isin(order, np.arange(64)).all()
        or not (abs(u) <= 1).all()
    ):
        raise ValueError("Invalid neutral query bank")
    x = hidden.astype(float)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("Invalid marker")
    x /= norm
    polarity = (
        labels[:, order][:, :, None, :] * np.array([1.0, -1.0])[None, None, :, None]
    )
    parts = []
    for variant in (0, 1):
        coeff = 0.5 * polarity * (variants[order] == variant)[None, :, None, :]
        if (coeff.sum(-1) != 0).any() or (abs(coeff).sum(-1) != 1).any():
            raise ValueError("Unpaired markers")
        d = np.einsum("wnse,nsed->wnsd", coeff, x[:, :, :4])
        center = np.einsum("wnse,nsed->wnsd", abs(coeff), x[:, :, :4])
        energy = (d * d).sum(-1)
        score = ((x[None, :, :, 4] - center) * d).sum(-1)
        parts.append(
            np.divide(
                score, energy, out=np.zeros_like(score), where=energy > 1e-12
            ).clip(-1, 1)
        )
    agree = (panel.base.vote(parts[0]) * panel.base.vote(parts[1])) == 1
    per_display = np.where(agree, (parts[0] + parts[1]) / 2, 0.0) * (
        1 - abs(u[..., None])
    )
    return (per_display[:, :, 0] - per_display[:, :, 1]) / 2


def combine(blank, u, e, drop):
    if (
        any(x.shape != (4, 128) or not np.isfinite(x).all() for x in (u, e, drop))
        or blank.shape != (128,)
        or not np.isfinite(blank).all()
    ):
        raise ValueError("Invalid scores")
    values = np.stack(
        [
            e,
            u + e,
            *(blank + g * e for g in GAINS),
            *(blank + g * (u + e) for g in GAINS),
            *(blank + 4 * u + g * e for g in GAINS),
            drop,
            *(blank + g * drop for g in GAINS),
        ],
        axis=1,
    )
    return panel.base.vote(values).astype(np.int8)


def report():
    src = panel.src
    d = io.load(src.DEST, PINS[7168])
    f = io.load(panel.DEST, PINS[7171])
    prior_bank = io.load(prior.DEST, PINS[7174])["bank"]
    u = f["readers"][:4, -1]
    beta = d["beta"].copy()
    beta[-4:] = 0
    drop = panel.previous.strength(
        d["gram"], d["index"][:, :2].copy(), f["readers"], beta
    )[:4]
    episodes = []
    added = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7169 + j, name), PINS[7169 + j])
        e = retrieve(
            raw["hidden"], d["order"], d["historyIndex"][:, 3], f["labels"][:4], u
        )
        extra = combine(panel.base.margin(raw["logits"][0]), u, e, drop)
        if not np.array_equal(extra[0, :14], f["choice"][j, [24, 25, *range(38, 50)]]):
            raise ValueError("R7171 direct control changed")
        episodes.append(e)
        added.append(extra)
    bank = np.concatenate((prior_bank, np.stack(added)), axis=2)
    return {
        "run": 7183,
        "registration": REG,
        "sources": [PINS[n] for n in (7168, 7169, 7170, 7171, 7174)],
        "readers": READERS,
        "direct": DIRECT,
        "layout": "Previous 25 readers plus 19 external controls. Only the stage-zero margin and pre-write markers feed the new direct readouts. Drop uses the frozen fit with the final four coefficients zeroed. This is a diagnostic on an already scored panel.",
    }, {"bank": bank, "episode": np.stack(episodes), "drop": drop, "u": u}


if __name__ == "__main__":
    io.save(DEST, *report())
