"""R1169. A sufficient certificate for sign invariance under direct memory writes."""

import numpy as np
import rtm_link_score as score
import torch

study, test = score.study, score.test


def global_limit(w, mode):
    assert mode in ("bilinear", "reverse", "linear")
    a = w[:, 1::2].sum(-1, keepdims=True) if mode == "linear" else w
    effect = a[2:, None, :] - a[None, :2, :]
    return float((-effect if mode == "reverse" else effect).min())


def local(x, w, mode):
    a, b = np.moveaxis(2 * np.asarray(x).reshape(-1, 2, 8), 1, 0)
    f, q = a[:, 2:].sum(1), b[:, 2:].sum(1)
    assert np.all((f > 0) & (f < 1) & (q > 0) & (q < 1))
    u, v = b.copy(), b.copy()
    u[:, 2:] = 0
    v[:, :2] = 0
    u /= u.sum(1, keepdims=True)
    v /= v.sum(1, keepdims=True)
    np.testing.assert_allclose(b - a, (q - f)[:, None] * (v - u), rtol=0, atol=1e-12)
    if mode == "linear":
        effect = (v - u) @ w[:, 1::2].sum(-1)
    else:
        effect = (
            (((v - u) @ w) * a).sum(1)
            if mode == "bilinear"
            else (((u - v) @ w) * b).sum(1)
        )
    z = (q - f) * effect
    log = test.prior.log_change(x)
    score64 = 0.5 * np.tanh(z / 2)
    assert np.all(effect >= global_limit(w, mode) - 1e-12)
    np.testing.assert_array_less(
        -1e-11 + log**2 * (1 + np.minimum(effect, 0)), (log + 16 * score64) * log
    )
    return log, score64, effect


def check(x, w, mode):
    log, s, effect = local(x, w, mode)
    control = {"matrix": w.tolist()}
    actual = test.reread("time_" + mode, control, x)
    discrepancy = float(abs(actual - s).max())
    assert discrepancy < 1e-6
    ideal, rounded = (log + 16 * s > 0), (log + 16 * actual > 0)
    assert not ((ideal != (log > 0)) & (effect > -1)).any()
    lower = global_limit(w, mode)
    return {
        "globalLower": lower,
        "global": lower > -1,
        "localLower": float(effect.min()),
        "count": len(x),
        "locallyProtected": int((effect > -1).sum()),
        "flips": int((ideal != (log > 0)).sum()),
        "floatFlips": int((rounded != (log > 0)).sum()),
        "roundingChanges": int((ideal != rounded).sum()),
        "drift": discrepancy,
    }


def report():
    source = study.source()
    _, rows = score.controls()
    ref = test.b.fresh.read(test.direct.PATH)
    assert test.digest(ref) == test.prior.trial.FROZEN
    result = {}
    for mode in ("bilinear", "reverse", "linear"):
        for label, v in (
            ("1167", rows[mode]["fit"]),
            ("1040", ref["outputs"]["time_" + mode]),
        ):
            result[label + "_" + mode] = {
                k: check(np.array(source[k]["x"]), np.asarray(v["matrix"]), mode)
                for k in ("train", "held")
            }
    old = rows["off"]
    code = rows["codebook"]
    align = np.mean(np.array(code["train"]) == old["train"]) < 0.5
    tr = 1 - np.array(code["train"])
    te = 1 - np.array(code["bits"])
    c = source["train"]
    cost = study.fit.Assignment(c["category"], c["twin"], "cpu")
    history = test.b.fresh.read(study.swap.audit.study.archive(None))
    assert test.digest(history) == study.swap.audit.stream.DIRECT
    reversed_row = study.decode(tr, te, {}, cost, np.array(old["table"]), history)
    np.testing.assert_array_equal(reversed_row["table"], code["table"][::-1])
    for a, b in zip(reversed_row["blocks"], code["blocks"], strict=True):
        np.testing.assert_array_equal(a["own"], b["own"])
    rates = {
        "own": score.hit(code["blocks"], "own").mean(0).tolist(),
        "alignedFrozen": score.hit(
            (reversed_row if align else code)["blocks"], "frozen"
        )
        .mean(0)
        .tolist(),
        "flipped": bool(align),
        "heldDifferent": int(
            ((te if align else code["bits"]) != np.array(old["bits"])).sum()
        ),
    }
    return {
        "run": 1169,
        "direct": score.LOCK,
        "newTargets": 0,
        "analyses": result,
        "codebook": rates,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    test.b.decoder.print_report(report())
