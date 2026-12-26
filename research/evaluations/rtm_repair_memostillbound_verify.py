"""R8373. Recover each hard write from raw logits and audit both oracle bounds."""

import numpy as np
import rtm_repair_memostill_policy as h
import rtm_repair_memostillbound_policy as p
import rtm_repair_memostillprobe_data as extra
from rtm_repair_memotwin_bound import audit

io, PINS = p.io, p.PINS
DEST = p.file(8373, "verify")
eq = np.testing.assert_array_equal


def _reference(v, truth):
    old, new, left, right, amount = v["bits"][128:].transpose(2, 0, 1)
    a, b = old != new, left != right
    state = 4 * amount + 2 * a + b
    eq(np.sort(state), np.tile(np.arange(8), (256, 1)))
    axes = np.stack((amount != 0, a, b, a == b), axis=1)
    direct = np.stack((~axes, axes), axis=2).reshape(256, 8, 8)
    tree = audit(v["episode"])
    keep = state != tree["choice"][:, None]
    eq(keep, truth["keep"])
    eq(direct[np.arange(256), truth["rule"]], truth["target"])
    eq(truth["target"][~keep], truth["reply"])
    return direct, tree["support"]


def _recover(x, fourth, direct, support, keep):
    """Place each observed binary prediction into its numeric rule column."""
    eq(x["best0"], x["repeat0"])
    eq(x["best0"], fourth["common"])
    eq(x["fingerprint"], fourth["fingerprint"])
    np.testing.assert_allclose(x["scores"], fourth["scores"], atol=1e-9, rtol=0)
    slots, missing = x["slot"], fourth["missing"]
    if (
        slots.shape != (256, 2, 3)
        or missing.shape != (256, 2)
        or slots.dtype.kind not in "iu"
        or missing.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid captured rule indices")
    inputs = (x, x, x, fourth)
    recorded = np.zeros((256, 8), bool)
    output = np.empty_like(direct)
    rows = np.arange(256)
    first = (~keep).argmax(axis=1)
    for bit in (0, 1):
        for k, name in enumerate(("best", "other", "outside", "fourth")):
            rule = slots[:, bit, k] if k < 3 else missing[:, bit]
            if not np.isin(rule, np.arange(8)).all() or recorded[rows, rule].any():
                raise ValueError("Invalid or duplicate rule in the captured writes")
            eq(direct[rows, rule, first], bit)
            eq(support[rows, rule], k < 2)
            logits = inputs[k][name + str(bit)]
            if logits.shape != (256, 8, 2) or not np.isfinite(logits).all():
                raise ValueError("Expected two finite logits per displayed state")
            output[rows, rule] = logits[..., 1] > logits[..., 0]
            recorded[rows, rule] = True
    eq(recorded, True)
    return output


def _bounds(internal, direct, target, keep):
    """Determine whether a strict win can be witnessed under the same selections."""
    diff = internal != direct
    fixed = np.zeros(256, bool)
    free = np.zeros(256, bool)
    for i in range(256):
        # Exclude the original query from both oracle bounds but not from diff.
        ok = (internal[i] == target[i])[:, keep[i]]
        win = ok & diff[i][:, keep[i]]
        fixed[i] = (ok.all(axis=1) & win.any(axis=1)).any()
        # If every column is coverable, a single strict win can be selected
        # there while filling all other columns with arbitrary correct rules.
        free[i] = ok.any(axis=0).all() and win.any()
    if (fixed & ~free).any():
        raise AssertionError("A fixed winning rule must remain feasible per state")
    counts = np.array(
        [diff.sum(), diff.any(axis=(1, 2)).sum(), fixed.sum(), free.sum()],
        dtype=np.int64,
    )
    return {
        "diff": diff,
        "fixed": fixed,
        "free": free,
        "counts": counts,
        "excluded": counts[2:] * 100 < 2 * 256,
    }


def report():
    v = io.load(h.p.DEST, PINS[8350])
    truth = io.load(h.p.file(8354, "score"), PINS[8354])
    policy = io.load(p.DEST, PINS[8371])
    score = io.load(p.file(8372, "score"), PINS[8372])
    direct, support = _reference(v, truth)
    eq(direct, policy["direct"])
    results = []
    for j, name in enumerate(extra.MODELS):
        x, _ = h.raw(j)
        fourth = io.load(extra.file(8363 + j, name), PINS[8363 + j])
        internal = _recover(x, fourth, direct, support, truth["keep"])
        eq(internal, policy["internal"][j])
        results.append(_bounds(internal, direct, truth["target"], truth["keep"]))
    checked = h.stack(results)
    for key, values in checked.items():
        eq(values, score[key], err_msg=key)
    return {
        "run": 8373,
        "registration": p.REG,
        "sources": [
            PINS[n]
            for n in (8240, 8241, 8350, 8351, 8352, 8354, 8363, 8364, 8371, 8372)
        ],
        "layout": "Every rule and state reconstructed from raw logits. Bounds compare identical rule choices on the seven unqueried states.",
    }, checked


if __name__ == "__main__":
    io.save(DEST, *report())
