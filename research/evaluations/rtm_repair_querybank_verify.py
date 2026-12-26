"""R7173. Replay query retrieval, physical interventions, restoration and counts."""

import numpy as np
import rtm_repair_querybank_score as score
import rtm_repair_reliant_audit as ref
from rtm_repair_freshtrust_check import _signals
from rtm_repair_querybank_check import reconstruct
from rtm_repair_querybank_counts import totals
from rtm_repair_querybank_physical import physical

p = score.p
src, io, PINS = score.src, score.io, score.PINS
DEST = src.file(7173, "verify")


def expanded(x, local):
    # All normal states are ++, with four-state repeats for the three readers.
    states = np.array([0] * 7 + [0, 1, 2, 3] * 2 + [1, 2, 3, 0, 0])
    out = x[states]
    out[18, local] = x[1, local]
    return out


def compare(raw, expected, slot):
    errors = []
    for name, array in expected.items():
        local = (np.arange(16) // 2 if name == "weight" else slot // 2) == 2
        wanted = expanded(array, local)
        seen = ref._read(raw, name, wanted.shape)
        if name in ("part", "agree", "episode"):
            # Native labels alter all marker states, and this control never
            # writes a retrieved score. Its neutral states are not saved.
            seen = np.delete(seen, 1, axis=0)
            wanted = np.delete(wanted, 1, axis=0)
        err = np.max(abs(wanted - seen))
        if err > (0 if name == "weight" else 1e-8):
            raise ValueError(f"Different {name} in retrieval")
        errors.append(err)
    return np.asarray(errors)


def audit(data, raw):
    slot, labels = ref._routes(data)
    text, weights = ref._memory(data, slot, labels)
    _, u, controls = ref._decide(text, weights[:, slot])
    s = _signals(data, slot, text)
    part, agree, e = reconstruct(
        raw["hidden"],
        data["order"],
        data["historyIndex"][:, 3],
        raw["labels"][7:11],
        u[:4],
    )
    errors = compare(
        raw,
        {
            "read": text,
            "weight": weights,
            "strength": u,
            "part": part,
            "agree": agree[..., None],
            "episode": e[..., None],
        },
        slot,
    )
    physical_errors = physical(data, raw)
    log = ref._read(raw, "logits", (20, 128, 2, 2))
    spread = log[..., 0] - log[..., 1]
    m = spread[..., 0] - spread[..., 1]
    top = ref._vote(m)
    # Order, sign alignment and scale are independent of the external gain.
    mean = (e[0, :, 0] - e[0, :, 1]) * 0.5
    axes = ref._hidden(raw["hidden"], data["order"], labels[slot])
    choices = [
        *top[:8],
        top[11],
        *ref._vote(text[0].T),
        *controls[0],
        ref._vote(s[0]),
        *ref._vote(axes),
        ref._vote(mean),
        ref._vote(mean + u[0]),
    ]
    for start, term in [
        (m[0], u[0]),
        (m[1], u[0]),
        (m[0], s[0]),
        (m[0], mean),
        (m[0], mean + u[0]),
        (m[0] + 4 * u[0], mean),
    ]:
        choices.extend(ref._vote(start + gain * term) for gain in (1, 4, 16, 64))
    bank = np.empty((4, 25, 128), np.int8)
    bank[:, 0] = top[[6, 15, 16, 17]]
    bank[:, 1:5] = ref._vote(text[:4].transpose(0, 2, 1))
    bank[:, 5:13] = controls[:4]
    bank[:, 13] = top[0]
    bank[:, 18] = ref._vote(s[:4])
    for j, k in enumerate([1, 4, 16, 64]):
        bank[:, 14 + j] = ref._vote(m[0] + k * u[:4])
        bank[:, 19 + j] = ref._vote(m[0] + k * s[:4])
    bank[:, 23] = top[7:11]
    bank[:, 24] = top[11:15]
    group = slot // 2 == 2
    target = log[7].copy()
    target[group] = log[8, group]
    local = top[7].copy()
    local[group] = top[8, group]
    checks = np.array(
        [
            abs(log[18] - target).max(),
            abs(log[19] - log[7]).max(),
            abs(raw["ordinaryError"]).max(),
            (top[18] != local).sum(),
            (top[19] != top[7]).sum(),
            np.count_nonzero(raw["ordinaryFirst"] != raw["ordinaryLast"]),
        ]
    )
    return np.stack(choices), bank, checks, errors, physical_errors


def report():
    data = io.load(src.DEST, PINS[7168])
    fixed = io.load(p.DEST, PINS[7171])
    result = io.load(score.DEST, PINS[7172])
    rows = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7169 + j, name), PINS[7169 + j])
        rows.append(audit(data, raw))
    choice, bank, checks, errors, physical_errors = (
        np.stack(x) for x in zip(*rows, strict=True)
    )
    passed = (checks[:, :3].max(-1) <= 0.002) & (checks[:, 3:].sum(-1) == 0)
    for k, x in (
        ("choice", choice),
        ("bank", bank),
        ("checks", checks),
        ("passed", passed),
    ):
        if not np.array_equal(fixed[k], x):
            raise ValueError(f"Divergent {k}")
    expected = totals(choice, data["index"], passed)
    if result.keys() != expected.keys() or not all(
        np.allclose(x, result[k], atol=1e-12, rtol=0) for k, x in expected.items()
    ):
        raise ValueError("Comparison changed")
    return {
        "run": 7173,
        "registration": p.REG,
        "sources": [PINS[n] for n in range(7168, 7173)],
        "layout": "Choice and state vote counts, reconstruction errors for read, weight, u, part, agreement, e, physical write errors and restoration checks. The native display has no active writes and its query vectors are not stored.",
    }, {
        "matched": np.array([choice.size, bank.size]),
        "readErrors": errors,
        "physical": physical_errors,
        "checks": checks,
        "passed": passed,
        "both": expected["both"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
