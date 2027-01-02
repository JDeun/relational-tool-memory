"""R7661. Recount numeric and positional decisions independently of scoring."""

import numpy as np
import rtm_repair_memoaux_verify as prior
from rtm_repair_apimemo_verify import _check

_EPS = 1e-12


def _numeric_first(d):
    position = np.asarray(d["oldPhi"], dtype=np.float64)
    both = np.asarray(d["testPhi"], dtype=np.float64)
    if (
        position.ndim != 5
        or both.ndim != 5
        or position.shape[:4] != (64, 2, 2, 2)
        or both.shape[:4] != (64, 2, 2, 2)
        or not 0 < position.shape[-1] < both.shape[-1]
        or not np.isfinite(both).all()
    ):
        raise ValueError("Malformed positional and numeric feature bank")
    width = position.shape[-1]
    np.testing.assert_array_equal(position, both[..., :width])

    # Test the numerical margin *per tool* before the product. Neither the
    # concatenation nor the product of the two sides is renormalized.
    def gap(features):
        change = features[:, :, 1, 0] - features[:, :, 1, 1]
        return (features[:, :, 0] * change[:, :, None, :]).sum(-1)

    term = gap(both[..., width:])
    side = np.where(abs(term) > _EPS, term, gap(position))
    product = side[:, 0, :, None] * side[:, 1, None, :]
    if not np.isfinite(product).all():
        raise ValueError("Invalid numeric-first margin")
    return product.reshape(64, 4)


def decisions(d, raw):
    product = _numeric_first(d)
    # R7646 reads the supplied no-numeric logits in slots 1 and 15,
    # rather than making assumptions about how those weights were trained.
    # Its direct controls use the two feature banks exactly as supplied.
    base, accuracy, brier = prior.decisions(d, raw)
    for r in raw:
        signals = np.asarray(r["signals"])
        if (
            signals.shape != (4, 1024, 2, 6)
            or signals.dtype.kind != "f"
            or not np.isfinite(signals).all()
        ):
            raise ValueError("Invalid six-channel signals")
        for k in (0, 1):
            np.testing.assert_array_equal(
                signals[2 * k, :, 0], signals[2 * k + 1, :, 0]
            )
            np.testing.assert_array_equal(signals[k, :, 1], signals[k + 2, :, 1])
    vote = np.empty((2, 64, 8, 4, 18), np.int8)
    vote[..., :17] = base
    for context, (_, left, right) in enumerate(np.ndindex(2, 2, 2)):
        margin = product if left == right else -product
        vote[:, :, context, :, 17] = np.where(abs(margin) <= _EPS, 0, np.sign(margin))
    return vote, accuracy, brier


def recount(vote):
    if (
        vote.shape != (2, 64, 8, 4, 18)
        or vote.dtype.kind != "i"
        or not np.isin(vote, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid two-tool choices")
    groups = np.zeros((2, 16, 18), np.int64)
    language = np.zeros((2, 2, 18), np.int64)
    domain = np.zeros((2, 2, 18), np.int64)
    for c, (lang, lf, rf) in enumerate(np.ndindex(2, 2, 2)):
        for w, (left, right) in enumerate(np.ndindex(2, 2)):
            target = 1 if (left ^ lf) == (right ^ rf) else -1
            credit = 1 + target * vote[:, :, c, w]
            groups += credit.reshape(2, 16, 4, 18).sum(2)
            domain += credit.reshape(2, 2, 32, 18).sum(2)
            language[:, lang] += credit.sum(1)
    groups = groups / (2 * 4 * 8 * 4)
    language = language / (2 * 64 * 4 * 4)
    domain = domain / (2 * 32 * 8 * 4)
    np.testing.assert_array_equal(domain, groups.reshape(2, 2, 8, 18).mean(2))
    np.testing.assert_array_equal(domain.mean(1), language.mean(1))
    if (groups[:, :, 11:14] != 0.5).any() or (language[:, :, 11:14] != 0.5).any():
        raise ValueError("Single-record predictions must be at chance")
    return {
        "expected": domain.mean(1),
        "domain": domain,
        "groups": groups,
        "language": language,
    }


def verify(d, raw, z, y):
    vote, accuracy, brier = decisions(d, raw)
    _check({"vote": z["vote"]}, {"vote": vote})
    result = dict(recount(vote), sideAccuracy=accuracy, brier=brier)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memonumeric_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7656])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7657)]
    z = io.load(src.file(7659, "policy"), pins[7659])
    y = io.load(src.file(7660, "score"), pins[7660])
    return {
        "run": 7661,
        "registration": src.REG,
        "sources": [pins[n] for n in range(7656, 7661)],
        "layout": "Rebuild eighteen choices, including the per-tool numeric fallback. Check single-side independence, per-tool probabilities and parity accuracy by family, domain and language.",
    }, verify(d, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memonumeric_data as src

    src.io.save(src.file(7661, "verify"), *report())
