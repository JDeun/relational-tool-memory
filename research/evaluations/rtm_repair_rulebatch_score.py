"""R7364. Integrate common and independent reversals at the same per-probe error rates."""

import numpy as np
import rtm_repair_rulebatch_policy as p
from rtm_repair_ruleprobe_score import summarize

io, PINS = p.io, p.PINS
LOCK = "13f055768090f03ee7d744ab96b9c04b98e0adc57e49fed1a31bf9f911c97b7f"
COMMIT = "e5a475629a8cdd4667bc4550c62a93152e921a68"
DEST = p.file(7364, "score")
EPS = 1e-12


def weights():
    correct, e = p.trust.ENV.T
    r = np.concatenate([e, np.zeros_like(e), np.ones_like(e)])
    w = np.repeat(((1 - correct) / 3)[:, None], 4, 1)
    w[:, 0] = correct
    return r, np.tile(w, (3, 1))[:, :, None] * np.stack([1 - r, r], 1)[:, None, :]


def law(c, bins, w, anchors):
    # Each component conditions on a fixed channel so every remaining
    # failure is independent. Omit the target before multiplying factors.
    cat = c.copy()
    if anchors:
        cat[list(p.REMOVED)] = 3
    freq = np.einsum("ehb,shbk->esk", w, cat[..., None] == np.arange(4))
    mass = np.zeros((len(w), 16, len(bins)))
    mass[:, :, 0] = 1
    for slot, rate in enumerate(freq.transpose(1, 0, 2)):
        stay = mass * (rate[:, 0] + rate[:, 3])[:, None, None]
        for j in range(2):
            stay[:, :, bins[:, j] > 0] += (
                mass[:, :, bins.sum(1) < 15] * rate[:, j + 1, None, None]
            )
        stay[:, slot] = mass[:, slot]
        mass = stay
    np.testing.assert_allclose(mass.sum(2), 1, rtol=0, atol=EPS)
    return mass


def mix(old, state):
    e = p.trust.ENV[:, 1]
    r, w = weights()
    base = np.concatenate([old["state"], state[0, ..., None]], axis=-1)

    def combine(table, anchors):
        dist = law(old["category"], old["bins"], w, anchors)
        prob = np.einsum(
            "esj,ehb,shbjar->esra", dist, w, np.eye(4)[table], optimize=True
        )
        return prob

    all_slots = combine(base, False)
    refs = combine(np.moveaxis(state[1:], 0, -1), True)
    count = np.stack([(1 - r) ** 2, 2 * r * (1 - r), r * r], 1)
    corrected = np.einsum("esrk,ek->esr", refs, count)
    independent, normal, reverse = np.split(
        np.concatenate([all_slots, corrected[..., None]], axis=-1), 3
    )
    fault = normal + (reverse - normal) * e[:, None, None, None]
    return np.stack([independent, fault])


def available(raw):
    # The old panel recorded a random check at index 4 and an extra probe
    # read at 5. Neither enters a matched comparison here.
    out = raw.copy()
    out[..., 4:6] = 0
    if not np.array_equal(out[:, :, 0], out[:, :, 1]):
        raise ValueError("Reused probe response")
    return out


def group(idx, raw, prob):
    votes = np.delete(raw[:, :, 0], 5, axis=-1)
    slots = idx[:, :2] @ np.array([2, 1])
    hit = 0.5 + np.einsum(
        "cetsp,mstj,t->mcetpj", prob[:, :, slots], votes, 0.5 - idx[:, 2], optimize=True
    )
    return np.stack([hit[:, :, :, idx[:, 0] == g].mean(3) for g in range(8)], 3)


def gates(g, passed):
    comparisons = []
    intra = []
    gaps = []
    for policy, refs in ((5, [0, 4]), (6, [5, 4])):
        delta = g[..., 3][..., policy, None] - g[..., 3][..., refs]
        shared = delta[:, 1].mean(1)
        ok = (
            (shared.mean(1) >= 0.01 - EPS)
            & ((shared.sum(1, keepdims=True) - shared).min(1) > 7 * EPS)
            & (delta.mean(3).min((1, 2)) >= -0.01 - EPS)
        )
        comparisons.append(ok & passed[:, None])
        z = g[..., policy, :].mean(1)
        full = np.concatenate((z[..., :5], z[..., 3:4], z[..., 5:]), -1)
        test = summarize(full, passed)
        intra.append(test["internal"])
        gaps.append(test["gaps"])
    return {
        "trust": np.stack(comparisons),
        "internal": np.stack(intra),
        "gaps": np.stack(gaps),
    }


def inputs():
    if LOCK != PINS[7363]:
        raise ValueError("Changed decisions")
    prior, fresh = p.timing.inputs()
    rows = []
    for d, f in zip(
        [p.timing.fresh.src.archive, p.timing.fresh.src], [prior, fresh], strict=True
    ):
        old = d is p.timing.fresh.src.archive
        idx = io.load(d.DEST, PINS[7339 if old else 7354])["index"]
        bank = f["raw"] if old else io.load(p.timing.fresh.DEST, PINS[7357])["raw"][0]
        rows.append((idx, available(bank), f))
    return (
        rows,
        io.load(p.DEST, LOCK),
        io.load(p.timing.fresh.DEST, PINS[7357])["passed"],
    )


def report():
    rows, plans, passed = inputs()
    prob = np.stack(
        [mix(f, s) for (_, _, f), s in zip(rows, plans["state"], strict=True)]
    )
    g = np.stack(
        [group(idx, raw, x) for (idx, raw, _), x in zip(rows, prob, strict=True)]
    )
    return {
        "run": 7364,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7357, 7363)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Groups by panel, model, independent/common, environment, operation, original five and two new policies, method. Method 4 unused; direct columns start at 5. Gates are for the new panel only.",
    }, {"mix": prob, "groups": g, **gates(g[1], passed)}


if __name__ == "__main__":
    io.save(DEST, *report())
