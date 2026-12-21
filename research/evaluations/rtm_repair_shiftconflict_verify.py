"""R7263. Rebuild the conflict mask, then count matched changes per path."""

import numpy as np
import rtm_repair_shiftconflict_score as s
from rtm_repair_shiftconflict_check import recount
from rtm_repair_stopaudit_verify import compare

p, io, PINS, src = s.p, s.io, s.PINS, s.src
DEST = p.file(7263, "verify")


def mask(index, states, C, raw):
    # R7257 checked all four marker reads against their original equivalents.
    parts = raw["part"][7:11]
    aligned = parts[:, :, 0] - parts[:, :, 1]
    a, b = aligned.transpose(2, 0, 1)
    oppose = ((a > 2e-12) & (b < -2e-12)) | ((b > 2e-12) & (a < -2e-12))
    keep = oppose & (abs(raw["drop"][7:11]) + 1e-12 >= 0.5)
    out = np.empty((*states.shape[:-1], 128), bool)
    for t, (g, lng, _) in enumerate(index):
        k = 2 * g + lng
        out[..., t] = keep[states[..., k], t] & (C[..., k] + 1e-12 >= 0.75)
    return out


def check(args, static, passed):
    groups, changes = recount(*args)
    gaps = []
    direct = (*range(1, 23), *range(25, 44), *range(49, 149), *range(152, 395))
    for k in range(-1, 8):
        idx = np.arange(8) != k
        a = groups[idx].mean(0)
        b = static[idx].mean(0)
        ref = np.column_stack(
            (
                a[:, 1],
                a[:, 4],
                b[:, 46],
                a[:, 2],
                a[:, 3],
                b[:, direct].max(1),
                a[:, 5:].max(1),
            )
        )
        gaps.append(a[:, :1] - ref)
    delta = np.stack(gaps)
    change = changes.sum(1)
    if not np.allclose(delta[0, :, 0], change[:, 2] - change[:, 3], rtol=0, atol=1e-12):
        raise ValueError("Inconsistent recovery counts")
    ok = (delta[0] + 1e-12 >= 0.01) & np.all(delta[1:] > 1e-12, 0) & passed[:, None]
    return {
        "group": groups,
        "changes": changes,
        "delta": delta,
        "accepted": ok,
        "both": np.asarray(ok.all()),
    }


def report():
    args, static, passed = s.inputs()
    index, state, history = p.inputs()
    if not np.array_equal(args[4], history["mode"][0]):
        raise ValueError("Changed fallback")
    for m, name in enumerate(src.MODELS):
        old = io.load(src.source.file(m + 7226, name), PINS[7226 + m])
        expected = mask(index, state, history["confidence"], old)
        if not np.array_equal(expected, args[5][m]):
            raise ValueError("Different conditional write")
    result = check(args, static, passed)
    compare(io.load(s.DEST, PINS[7262]), result)
    return {
        "run": 7263,
        "registration": p.REG,
        "sources": [
            PINS[n]
            for n in (7160, 7226, 7227, 7231, 7234, 7252, 7255, 7256, 7257, 7261, 7262)
        ],
        "layout": "Rebuilt all triggers using the preceding panel markers, counted events and weighted comparisons on individual paths, and reselected external gains in each subset.",
    }, {"passed": passed, "changes": result["changes"], "both": result["both"]}


if __name__ == "__main__":
    io.save(DEST, *report())
