"""R7289. Compare query-dependent transport with the same evidence computed directly."""

import numpy as np
import rtm_repair_queryfit_policy as p

io, PINS, src = p.io, p.PINS, p.src
DEST = src.file(7289, "score")
LOCK = "91de61e131ae095780185c71461bd34405a1869a1f34c24f3a01ca66e24890bf"
COMMIT = "89f789f260cfc014386ffef8d2ba4d9adf2681e8"
GAPS = (
    "off",
    "relation",
    "fusion",
    "swap",
    "equal",
    "always",
    "opposite",
    "relationDirect",
    "evidenceDirect",
    "axisDirect",
    "pure",
)


def summarize(groups, passed):
    if (
        groups.shape != (8, 2, 252)
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
        or not ((groups >= -1e-12) & (groups <= 1 + 1e-12)).all()
    ):
        raise ValueError("Invalid operation scores")
    a = p.prev.base.subsets(groups)
    refs = [a[..., i] for i in range(1, 8)]
    refs.extend(a[..., k : k + 81].max(-1) for k in (8, 89, 170))
    refs.append(a[..., 251])
    gaps = a[..., 0, None] - np.stack(refs, -1)
    ok = (
        (gaps[0] >= np.array([0.03] + [0.01] * 10) - 1e-12)
        & (gaps[1:].min(0) > 1e-12)
        & passed[:, None]
    )
    return {"group": groups, "delta": gaps, "accepted": ok, "both": np.array(ok.all())}


def integrate(index, f, mass):
    w = p.prev.dev.probabilities(mass).ravel()
    slot = 2 * index[:, 0] + index[:, 1]
    z = f["stages"][..., slot, :].reshape(-1, 128, 8)
    # Collapse identical paths before looking up the 244 controls for each stage.
    joint = np.stack([np.einsum("k,ktr->tr", w, z == b) for b in range(21)])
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
                np.einsum("st,stb->tb", joint[..., 0], v[..., 1:]),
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
    choices = np.bincount(use.ravel(), weights=np.repeat(w / 16, 16), minlength=2)
    inspections = 32 + w @ f["calls"].reshape(-1, 16).sum(-1)
    normal = (0.5 + f["raw"] * sign[None, None, :, None]).sum(2)
    result.update(
        effects=np.stack(effects),
        use=choices,
        inspections=np.asarray(inspections),
        clean=normal[:, [0, 1, 5, 9, 13, 17]],
    )
    return result


def inputs():
    if LOCK != PINS[7288]:
        raise ValueError("Changed frozen memory choices")
    return (
        io.load(src.DEST, PINS[7285])["index"],
        io.load(p.DEST, LOCK),
        io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"][1],
    )


def report():
    return {
        "run": 7289,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7285, 7288)],
        "freeze": LOCK,
        "commit": COMMIT,
        "gaps": GAPS,
        "layout": "Eight internal, then three grids of 81 neutral direct gains and one standalone direct score. Effects are mass/gains/losses by 0/1/2 remaining errors vs fusion. Clean scores of off, relation, fusion, weighted, reversed and equal transport. Inspections include 32 calibration calls.",
    }, integrate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
