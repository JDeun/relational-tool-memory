"""R5626. Hold the last 64 calibration blocks fixed and change the first 192."""

import json
from contextlib import ExitStack
from math import comb

import numpy as np
import rtm_carry_online_budget_confirmation_source_chain as chain

ref, shift, io = chain.ref, chain.shift, chain.io
REG = "92ffb691d388fb83bc660fa64896da7f139c1466"
LOCK = "f14531faaa0125c66b18f0d8b6054a1272893eab6459eb874c48ebaa281ac048"
DEST = ref.DEST.with_name("rtm-autoresearch-5626-confirmation-source-window.json")
RAW = DEST.with_suffix(".npz")
GATES = ("stable", "changed", "both", "unique")
WINDOWS = ("all", "recent", "none")
ARMS = (*chain.ARMS[:5], "constant-law", "known")


def binomial(n, p):
    return np.array([comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)])


def laws():
    totals = []
    for switched in (0, 1):
        rows = []
        for idx, s in enumerate(ref.RISKS):
            prev = ref.probability(ref.RISKS[idx ^ switched])
            now = ref.probability(s)
            w = np.convolve(binomial(192, prev), binomial(64, now))
            np.testing.assert_allclose(w.sum(), 1, atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                w @ np.arange(257), 192 * prev + 64 * now, atol=1e-10, rtol=0
            )
            rows.append(w)
        totals.append(rows)
    np.testing.assert_allclose(totals[0], ref.posterior(256)[0], rtol=0, atol=1e-12)
    return np.array(totals)


def qualify(scores, failed):
    # Average over the two actual risks separately for each length.
    risk = scores[..., 0].reshape(len(failed), 2, 3, 2, 5, 7).mean(3)
    delta = risk[:, :, 0, :, 0] - risk[:, :, 1, :, 0]
    stable = (delta[:, 0] < 0).all(1) & ~failed
    changed = (delta[:, 1] > 0).all(1) & ~failed
    selected = risk[:, (0, 1), (0, 1)]
    beats = (selected[..., 0, None] < selected[..., 1:4]).all((1, 2, 3))
    return np.stack(
        [stable, changed, stable & changed, stable & changed & beats], axis=-1
    ), delta


def study(name, pops, weights, old, oracle, new, archive):
    failed = old[name + "_failed"] | new[name + "_failed"]
    np.testing.assert_array_equal(archive[name + "_failed"], failed)
    x, h = chain.pair(old[name + "_logits"], new[name + "_hazards"])
    hz = h[..., new["keys"][:, 0] == 256]
    fixed = archive[name + "_scores"][:, [3, 2, 0]]
    scores = np.stack([fixed, fixed], axis=1)
    # Recent-only and no calibration have exactly the R5625 distribution
    # for both populations. Only the all-history distribution changes.
    for i, law in enumerate(pops):
        idx = ref.RISKS.index(shift.CELLS[i][0])
        w = weights[1, idx]
        scores[:, 1, 0, i, :5] = chain.scoring.marginal(x, law, hz, w)
        policy = oracle[f"scores_256_{i}"]
        np.testing.assert_allclose(
            fixed[:, 0, i, 5],
            np.broadcast_to(weights[0, idx] @ policy, (len(failed), 5)),
            rtol=0,
            atol=1e-12,
        )
        scores[:, 1, 0, i, 5] = w @ policy
        np.testing.assert_allclose(
            scores[:, 1, 0, i, 4], fixed[:, 0, i, 4], rtol=0, atol=1e-12
        )
    flags, gap = qualify(scores, failed)
    counts = dict(zip(GATES, flags.sum(0).tolist(), strict=True))
    return {
        "counts": counts,
        "failed": int(failed.sum()),
        "confirmed": counts["both"] >= 60,
        "pass": counts["unique"] >= 60,
        "means": scores.mean((0, 3)).tolist(),
        "byLaw": scores.mean(0).tolist(),
        "allMinusRecent": gap.mean(0).tolist(),
    }, {"gap": gap, "scores": scores, "flags": flags}


def report():
    pops = [shift.population(n, s) for s, n in shift.CELLS]
    w = laws()
    doc = {
        "run": 5626,
        "registration": REG,
        "inputs": [*chain.LOCKS, LOCK],
        "windows": WINDOWS,
        "states": ["stable-risk", "changed-risk"],
        "arms": ARMS,
        "fields": chain.scoring.FIELDS,
        "gates": GATES,
        "laws": [p[0] for p in pops],
        "axes": {
            "scores": "repeat state window law arm field",
            "gap": "repeat state length, all minus recent internal Brier",
            "means": "state window arm field",
            "byLaw": "state window law arm field",
            "weights": "state current-risk t",
        },
    }
    raw = {"weights": w}
    with ExitStack() as stack:
        data = []
        for p, lock in zip((*chain.INPUTS, chain.DEST), doc["inputs"], strict=True):
            if (
                io.sha(p) != lock
                or io.sha(p.with_suffix(".npz")) != json.loads(p.read_text())["raw"]
            ):
                raise ValueError("Changed input")
            data.append(stack.enter_context(np.load(p.with_suffix(".npz"))))
        for name in shift.MODELS:
            doc[name], values = study(name, pops, w, *data)
            print(name, doc[name]["counts"], flush=True)
            raw.update({name + "_" + k: v for k, v in values.items()})
    doc["joint"] = dict(
        zip(
            GATES, (raw["qwen_flags"] & raw["gemma_flags"]).sum(0).tolist(), strict=True
        )
    )
    np.testing.assert_allclose(
        raw["qwen_scores"][..., 1, :],
        raw["gemma_scores"][..., 1, :],
        rtol=0,
        atol=1e-12,
    )
    for key in ("confirmed", "pass"):
        doc[key] = all(doc[n][key] for n in shift.MODELS)
    return doc, raw


def save(doc, raw):
    doc["raw"] = io.write_arrays(
        RAW,
        registration=REG,
        run=5626,
        fields=chain.scoring.FIELDS,
        gates=GATES,
        arms=ARMS,
        **raw,
    )
    data = (
        json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(data)
    if DEST.read_text() != data:
        raise ValueError("Reproduction changed")
    print(io.sha(DEST))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    save(*report())
