"""Post-seal comparisons of layer-42 actions and actually continued margins."""

import numpy as np
from rtm_repair_memodaydory_overlap import compare
from rtm_repair_memodaydory_swap import evaluate as paired

CANDIDATE = 11
ARMS = (11, 12, 13, 14, 17, 18)


def _errors(a, b, mask):
    delta = a[mask] - b[mask]
    return {
        "mae": float(abs(delta).mean()) if delta.size else None,
        "rmse": float(np.sqrt((delta**2).mean())) if delta.size else None,
        "max": float(abs(delta).max()) if delta.size else None,
        "signFlips": int(((a[mask] > 0) != (b[mask] > 0)).sum()),
    }


def diagnostics(raw, yes, layout):
    """Compare 11 with each alternative within fixed pre-write relation bands.

    The .25 score crossing and the actual stop are different for arm 17.
    Tail and corrected-margin comparisons use only jointly pending rows.
    A gain means only 11 is correct; a loss means only the other arm is.
    """
    c = CANDIDATE
    bits, strong, sent, pending = (
        raw[k] for k in ("bits", "strong", "sent", "pending")
    )
    if (strong & sent).any() or not np.array_equal(pending, ~(strong | sent)):
        raise ValueError("Inconsistent exit masks")
    final, tail = (raw[k].astype(float) for k in ("final", "tail"))
    y = yes.reshape(8, 8)
    # These synthetic signs go only to decision-count routines. Never score
    # a missing tail as zero or use a fabricated magnitude in a loss.
    signed = np.where(pending, final, np.where(bits, 1, -1)).reshape(19, 8, 4, 2)
    target = y.reshape(8, 4, 2)
    pair = paired(signed, target, layout)
    relative = compare(signed, target, layout, c)
    if pair["hits"] != relative["hits"] or not np.array_equal(
        signed > 0, bits.reshape(signed.shape)
    ):
        raise ValueError("Paired decision mismatch")

    score = raw["score"]
    before = np.abs(raw["orientation"][c]) >= 0.25
    confident = np.abs(score) >= 0.25
    good = bits == y
    active = raw["amplitude"][c] != 0
    magnitude = np.repeat(np.abs(raw["raw"][c]), 2, axis=1)

    def describe(mask, j):
        common = mask & pending[c] & pending[j]
        early = mask & ~pending[c] & ~pending[j]
        differs = bits[c] != bits[j]
        return {
            "strong": int((mask & strong[j]).sum()),
            "sent": int((mask & sent[j]).sum()),
            "earlyHits": int((mask & ~pending[j] & good[j]).sum()),
            "pending": int((mask & pending[j]).sum()),
            "hits": int((mask & good[j]).sum()),
            "crossedUp": int((mask & ~before & confident[j]).sum()),
            "crossedDown": int((mask & before & ~confident[j]).sum()),
            "thresholdDiff": int((mask & (confident[j] != confident[c])).sum()),
            "actionDiff": int(
                (mask & ((strong[c] != strong[j]) | (sent[c] != sent[j]))).sum()
            ),
            "earlyFlips": int((early & differs).sum()),
            "differentExitFlips": int(
                (mask & (pending[c] != pending[j]) & differs).sum()
            ),
            "gains": int((mask & differs & good[c]).sum()),
            "losses": int((mask & differs & good[j]).sum()),
            "jointPending": int(common.sum()),
            "tail": _errors(tail[c], tail[j], common),
            "final": _errors(final[c], final[j], common),
        }

    bands = {}
    for name, mask in (
        ("overall", np.ones_like(active)),
        ("weak", (magnitude > 0) & (magnitude < 0.25)),
        ("accepted", magnitude >= 0.25),
        ("zero", magnitude == 0),
    ):
        bands[name] = {
            "pairs": int(mask.sum()) // 2,
            "activeRows": int((active & mask).sum()),
            "arms": {str(j): describe(mask, j) for j in ARMS},
        }
    loss = np.logaddexp(0, np.where(y, -final, final))
    return {
        "paired": pair,
        "relative": relative,
        "bands": bands,
        "pendingLogLoss": {
            str(j): float(loss[j][m].mean()) if m.any() else None
            for j, m in enumerate(pending)
        },
    }
