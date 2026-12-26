"""R7474. Verify four source gates after a counterfactual header swap."""

import numpy as np
from rtm_repair_apimemo_verify import _check

_MODELS = ("qwen", "gemma")
_ROWS = (8, 4, 2, 2, 2)


def _feature(x, shape):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("Invalid gate input")
    return a


def decisions(old, raw):
    """Reapply the original reader to the two displays of each new header."""
    if len(raw) != 2:
        raise ValueError("Expected both frozen backbones")
    original = _feature(old["hidden"], (2, 32, 4, 2, 2, 2))
    char = _feature(old["char"], (4, 2, 2))
    gates = np.empty((2, 2, *_ROWS, 4), dtype=bool)
    for m, model in enumerate(_MODELS):
        weight = np.asarray(old[model + "Weight"], dtype=float)
        if weight.ndim != 1 or not weight.size or not np.isfinite(weight).all():
            raise ValueError("Invalid frozen weight")
        h = _feature(raw[m]["h"], (512, weight.size))
        paired = (h[::2] + h[1::2]) / 2
        lengths = np.sqrt(np.sum(paired * paired, axis=1))
        if (lengths <= 0).any() or not np.isfinite(lengths).all():
            raise ValueError("Invalid hidden norm")
        swapped = ((paired / lengths[:, None]) @ weight).reshape(_ROWS)
        ask = _feature(raw[m]["ask"], (4, 2, 2, 2, 2))
        ab = ask[..., 0, 0] - ask[..., 0, 1]
        ba = ask[..., 1, 0] - ask[..., 1, 1]
        choose_f = ab - ba > 1e-12
        for row in np.ndindex(_ROWS):
            i, style, language, _, name = row
            key = style, language, name
            old_hidden = original[m, 4 * i + 1, *row[1:]]
            for mapping, score in enumerate((old_hidden, swapped[row])):
                predicted_f = score > 1e-10
                gates[(m, mapping, *row)] = (
                    predicted_f,
                    char[key] > 1e-10,
                    predicted_f if not mapping else not predicted_f,
                    choose_f[key] if not mapping else not choose_f[key],
                )
    return {"gates": gates}


def rebuild(z):
    """Match the same item, paraphrase, language, slip and name across mappings."""
    gates = np.asarray(z["gates"])
    if gates.shape != (2, 2, *_ROWS, 4) or gates.dtype.kind != "b":
        raise ValueError("Expected four boolean gates in both header assignments")
    by_language = np.empty((2, 2, 2, 4))
    both = np.empty((2, 4))
    passed = np.empty((2, 4), dtype=bool)
    for m, method in np.ndindex(2, 4):
        # Original F requests and swapped S requests require the function.
        first = gates[m, 0, ..., method] == [False, True]
        second = gates[m, 1, ..., method] == [True, False]
        for mapping, correct in enumerate((first, second)):
            for lang in (0, 1):
                by_language[m, mapping, lang, method] = correct[:, :, lang].mean()
        both[m, method] = np.count_nonzero(first & second) / first.size
        passed[m, method] = (
            np.all(by_language[m, :, :, method] >= 0.70) and both[m, method] >= 0.60
        )
    return {"byLanguage": by_language, "both": both, "passed": passed}


def report():
    import rtm_repair_memoswap_data as src

    io, pins = src.io, src.PINS
    old = io.load(src.prior.file(7466, "policy"), pins[7466])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(_MODELS, 7470)]
    z = decisions(old, raw)
    y = rebuild(z)
    for n, label, expected in ((7472, "policy", z), (7473, "score", y)):
        saved = io.load(src.file(n, label), pins[n])
        _check({k: saved[k] for k in expected}, expected)
    return {
        "run": 7474,
        "registration": src.REG,
        "sources": [pins[n] for n in (7466, 7470, 7471, 7472, 7473)],
        "layout": "Replay four gates with frozen weights and paired label queries. Check both mapping-by-language accuracies and the fraction correct for both headers of the same request.",
    }, y


if __name__ == "__main__":
    import rtm_repair_memoswap_data as src

    src.io.save(src.file(7474, "verify"), *report())
