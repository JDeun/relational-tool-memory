"""R7604. Reconstruct independent gates before validating the protection criteria."""

import numpy as np
import rtm_repair_memofit_data as src
from rtm_repair_apimemo_verify import _check


def _unit(rows):
    x = np.asarray(rows, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Invalid hidden states")
    norms = np.sqrt(np.einsum("ij,ij->i", x, x))
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Cannot normalize hidden states")
    return x / norms[:, None]


def _tail_tokens(ids, lengths, n):
    keys, numbers = np.asarray(ids), np.asarray(lengths)
    if (
        keys.ndim != 2
        or keys.shape[0] != n
        or numbers.shape != (n,)
        or keys.dtype.kind not in "iu"
        or numbers.dtype.kind not in "iu"
        or np.any(numbers < 1)
        or np.any(numbers > keys.shape[1])
    ):
        raise ValueError("Invalid padded prompts")
    tail = np.array([row[int(k) - 1] for row, k in zip(keys, numbers, strict=True)])
    if np.any(tail < 0):
        raise ValueError("Padding cannot be a final token")
    return tail


def _model(d, r, name):
    anchor = np.asarray(d[name + "_anchor"], dtype=float)
    endings = np.asarray(d[name + "_endings"])
    if (
        anchor.ndim != 1
        or not np.isclose(np.linalg.norm(anchor), 1, atol=1e-12, rtol=0)
        or endings.ndim != 1
        or not endings.size
        or endings.dtype.kind not in "iu"
        or np.any(endings < 0)
    ):
        raise ValueError("Unexpected tool reference")
    reference = _unit(r["referenceH"])
    if reference.shape != (24, len(anchor)):
        raise ValueError("Expected 24 reference states")
    ordinary = _unit(reference.mean(axis=0, keepdims=True))[0]
    seen = set(endings.tolist())

    def gates(states, tail):
        queries = _unit(states)
        if queries.shape != (len(tail), len(anchor)):
            raise ValueError("Mismatched query states and token counts")
        # Ties are blocked. No candidate logits enter either gate.
        decision = np.ones((3, len(tail)), dtype=bool)
        decision[1] = [token in seen for token in tail]
        decision[2] = (queries @ anchor) > (queries @ ordinary)
        return decision

    stress = _tail_tokens(r["stressIds"], r["stressLength"], 48)
    main = _tail_tokens(r["neutral"], r["tokens"], 1280)[:1024]
    return gates(r["stressH"], stress), gates(r["h"], main)


def decisions(d, raw):
    rows = [_model(d, r, name) for r, name in zip(raw, src.MODELS, strict=True)]
    return {
        "open": np.stack([q for q, _ in rows]),
        "tool": np.stack([t for _, t in rows]),
    }


def _stress(r):
    tv, kl = (np.asarray(r[k], float) for k in ("tvBlocks", "klBlocks"))
    original, changed = (np.asarray(r[k]) for k in ("baseIds", "alteredIds"))
    if (
        tv.ndim != 3
        or tv.shape[:2] != (3, 48)
        or not tv.shape[-1]
        or kl.shape != tv.shape
        or not np.isfinite(tv).all()
        or not np.isfinite(kl).all()
        or np.any(tv < 0)
        or original.shape != (48,)
        or changed.shape != (3, 48)
        or any(a.dtype.kind not in "iu" or (a < 0).any() for a in (original, changed))
    ):
        raise ValueError("Invalid vocabulary summaries")
    # Blocks already contain the one-half factor for total variation.
    # KL contributions may be negative before reduction over vocabulary.
    return tv.sum(axis=(0, 2)), kl.sum(axis=(0, 2)), (changed != original).sum(axis=0)


def recount(raw, z, expected):
    expected = np.asarray(expected, dtype=float)
    if (
        expected.shape != (2, 3, 2, 2)
        or not np.isfinite(expected).all()
        or np.any((expected < 0) | (expected > 1))
    ):
        raise ValueError("Expected stable and reversed response accuracies")
    shape = (2, 3, 2)
    tv = np.zeros(shape)
    kl = np.zeros(shape)
    flips = np.zeros(shape, dtype=np.int64)
    admitted = np.zeros_like(flips)
    for model, r in enumerate(raw):
        distances, divergences, changes = _stress(r)
        for gate, group in np.ndindex(3, 2):
            j = (model, gate, group)
            lo = 24 * group
            allowed = lo + np.flatnonzero(z["open"][model, gate, lo : lo + 24])
            admitted[j] = len(allowed)
            # Each blocked prompt contributes three zeros to the mean.
            tv[j] = distances[allowed].sum() / 72
            kl[j] = divergences[allowed].sum() / 72
            flips[j] = changes[allowed].sum()
    keep = [
        i
        for i, (_, _, owner, request, _, _) in enumerate(np.ndindex(32, 2, 2, 2, 2, 2))
        if owner == request
    ]
    retained = z["tool"][:, :, keep].mean(axis=2)
    protected = (
        (admitted[:, 2] <= 1).all(axis=1)
        & (flips[:, 2] <= 1).all(axis=1)
        & (tv[:, 2] <= 0.01 + 1e-12).all(axis=1)
        & (tv[:, 2] <= tv[:, 0] / 2 + 1e-12).all(axis=1)
        & (admitted[:, 1, 1] - admitted[:, 2, 1] >= 6)
        & (retained[:, 2] >= 0.95)
        & (expected[:, 0] - expected[:, 2] <= 0.005 + 1e-12).all(axis=(1, 2))
    )
    return {
        "tv": tv,
        "kl": kl,
        "flips": flips,
        "admitted": admitted,
        "retained": retained,
        "protected": protected,
    }


def verify(d, raw, z, y):
    fresh = decisions(d, raw)
    _check({k: z[k] for k in fresh}, fresh)
    scores = recount(raw, fresh, y["expected"])
    _check({k: y[k] for k in scores}, scores)
    return scores


def tools(d, raw, z, y):
    import rtm_repair_memofit_verify as fit

    values = fit._features(d)
    joint = fit._joint()
    gates, weighted = fit._gate(values, joint)
    np.testing.assert_array_equal(z["gate"], gates[..., 0])
    rates = []
    for i in range(3):
        rows = []
        for r, mask in zip(raw, z["tool"], strict=True):
            logits = r["logits"].copy()
            logits[:, :, 0] = np.where(mask[i, :, None], logits[:, :, 0], r["off"])
            rows.append(dict(r, logits=logits))
        v = fit._actions(values, rows)
        np.testing.assert_array_equal(z["choices"][:, i], v[..., [0, 5]])
        rates.append(
            fit._integrate(joint, v, gates, weighted)["expected"][..., [0, 12]]
        )
    check = np.stack(rates, 1)
    np.testing.assert_allclose(check, y["expected"], atol=1e-12, rtol=0)
    return check


def report():
    import rtm_repair_memoblock_policy as p

    io, pins = p.io, p.PINS
    d = io.load(src.DEST, pins[7596])
    raw = [
        io.load(src.file(n, name), pins[n]) for n, name in enumerate(src.MODELS, 7597)
    ]
    z = io.load(p.DEST, pins[7602])
    y = io.load(p.file(7603, "score"), pins[7603])
    return {
        "run": 7604,
        "registration": p.REG,
        "sources": [pins[n] for n in (7596, 7597, 7598, 7602, 7603)],
        "layout": "Rebuild both gates from terminal token IDs and pre-edit states. Recount interference and tool retention, recomputing accuracy after suppressing each blocked edit.",
    }, dict(verify(d, raw, z, y), expected=tools(d, raw, z, y))


if __name__ == "__main__":
    import rtm_repair_memoblock_policy as p

    p.io.save(p.file(7604, "verify"), *report())
