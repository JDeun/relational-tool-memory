"""R7274. Expected gains from withholding the less reliable of two past inputs."""

import numpy as np
import rtm_repair_reweigh_policy as p

io, PINS, src = p.io, p.PINS, p.src
DEST = src.file(7274, "score")
LOCK = "0b6654ee034814f30a463b3375ec34eba97d5ce2ef92b423f11800b77079611b"
COMMIT = "583397a9bd3a8380ac40d93a783f332590b97a44"
GAPS = (
    "off",
    "relation",
    "fusion",
    "swap",
    "omit",
    "fullDirect",
    "fullPure",
    "matchedDirect",
    "matchedPure",
)


def summarize(groups, passed):
    if (
        groups.shape != (8, 2, 170)
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
        or not ((groups >= -1e-12) & (groups <= 1 + 1e-12)).all()
    ):
        raise ValueError("Invalid operation scores")
    a = p.prev.base.subsets(groups)
    refs = [a[..., i] for i in range(1, 6)]
    for k in (6, 88):
        refs.extend((a[..., k : k + 81].max(-1), a[..., k + 81]))
    gaps = a[..., 0, None] - np.stack(refs, -1)
    ok = (
        (gaps[0] >= np.array([0.03] + [0.01] * 8) - 1e-12)
        & (gaps[1:].min(0) > 1e-12)
        & passed[:, None]
    )
    return {"group": groups, "delta": gaps, "accepted": ok, "both": np.array(ok.all())}


def integrate(index, f, mass):
    w = p.prev.dev.probabilities(mass).ravel()
    slot = 2 * index[:, 0] + index[:, 1]
    z = f["stages"][..., slot, :].reshape(-1, 128, 6)
    # Collapse identical paths before looking up the 82 controls for each stage.
    joint = np.stack([np.einsum("k,ktr->tr", w, z == b) for b in range(13)])
    status = np.array([0, 2, 1, 1])[z[..., 3] - 5]
    rows = np.arange(128)
    sign = 0.5 - index[:, 2]
    groups = (index[:, 0] == np.arange(8)[:, None]) / 16
    outcomes = []
    effects = []
    for v in f["raw"]:
        clean = v[..., 0]
        ballots = np.concatenate(
            [
                np.einsum("str,st->tr", joint, clean),
                *(np.einsum("st,stb->tb", joint[..., j], v[..., 1:]) for j in (3, 0)),
            ],
            1,
        )
        outcomes.append(groups @ (0.5 + ballots * sign[:, None]))
        diff = sign * (clean[z[..., 0], rows] - clean[z[..., 3], rows])
        terms = np.stack(
            [np.ones_like(diff), np.maximum(0, diff), np.maximum(0, -diff)]
        )
        effects.append(
            np.stack(
                [
                    np.einsum("k,kt,rkt->r", w, status == k, terms) / 128
                    for k in range(3)
                ]
            )
        )
    result = summarize(np.stack(outcomes, 1), f["passed"])
    use = f["use"].reshape(-1, 16)
    choices = np.bincount(use.ravel(), weights=np.repeat(w / 16, 16), minlength=4)
    inspections = 32 + w @ f["calls"].reshape(-1, 16).sum(-1)
    normal = (0.5 + f["raw"] * sign[None, None, :, None]).sum(2)
    result.update(
        effects=np.stack(effects),
        use=choices,
        inspections=np.asarray(inspections),
        clean=normal[:, [0, 1, 5, 9, 11]],
    )
    return result


def inputs():
    if LOCK != PINS[7273]:
        raise ValueError("Changed frozen memory choices")
    return (
        io.load(src.DEST, PINS[7270])["index"],
        io.load(p.DEST, LOCK),
        io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"][1],
    )


def report():
    return {
        "run": 7274,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7270, 7273)],
        "freeze": LOCK,
        "commit": COMMIT,
        "gaps": GAPS,
        "layout": "Six internal, then 81 gains and pure direct for full and matched support. Effects are mass/gains/losses by 0/1/2 remaining errors vs fusion. Clean scores of off, relation, fusion, first only and second only. Inspections include 32 calibration calls.",
    }, integrate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
