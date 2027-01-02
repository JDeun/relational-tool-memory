"""R7257. Reconstruct each constrained marker update and every scored comparison."""

import numpy as np
import rtm_repair_queryshift_score as score
from rtm_repair_queryshift_check import rebuild
from rtm_repair_queryshift_controls import external
from rtm_repair_queryshift_counts import audit
from rtm_repair_reliant_audit import _vote
from rtm_repair_stopaudit_verify import compare

p, io, PINS, src = score.p, score.io, score.PINS, score.src
DEST = src.file(7257, "verify")


def same(x, y, key, tol=1e-5):
    if x.shape != y.shape or not np.allclose(x, y, atol=tol, rtol=0):
        raise ValueError(f"Incorrect {key}")


def choices(x):
    v = x.astype(float)
    ab = v[..., 0] - v[..., 1]
    return _vote(ab[..., 0] - ab[..., 1])


def verify_trace(data, new, old):
    for key in ("bank", "axis", "positions", "tokens", "historyTokens", "hidden"):
        same(new[key], old[key], key, 0)
    for key in ("ordinaryError", "ordinaryFirst", "ordinaryLast"):
        if new[key].shape != (24,):
            raise ValueError("Incomplete ordinary replay")
    if (
        new["repeat"].shape != (15, 128, 2, 4)
        or not ((new["repeat"] >= 0) & (new["repeat"] <= 1e-5)).all()
    ):
        raise ValueError("Unexpected marker changes")
    axis = new["axis"]
    early = new["hidden"].reshape(256, 5, -1)
    late = new["tail"].reshape(256, 5, -1)
    if early.shape != late.shape or new["logits"].shape != (15, 128, 2, 2):
        raise ValueError("Missing neutral states")
    variant = data["historyIndex"][:, 3][data["order"]]
    pairs = np.repeat(variant, 2, axis=0)
    norm = np.linalg.norm(early[:, 4].astype(float), axis=1)
    group = data["index"][:, 0]
    for t, ref in enumerate([7] + [7, 8, 9, 10] * 3 + [18, 7]):
        signs = old["labels"][ref]
        # In R7226/7 the dropped-coefficient relation was captured at every stage.
        d = old["drop"][ref]
        same(new["labels"][t], signs, "labels", 0)
        same(new["drop"][t], d, "d")
        signed = (d[:, None] * [1, -1]).ravel()
        labels = signs.reshape(256, 4)
        direction = 0 if t < 5 else -1 if 9 <= t <= 12 else 1
        edit, part = rebuild(early, labels, pairs, signed, axis, direction)
        same(new["part"][t], part.reshape(128, 2, 2), "early read")
        tail = late.copy()
        if direction:
            k = 0 if t >= 13 else (t - 5) // 2
            actual = new["edited"][k].reshape(256, -1)
            relative = (actual.astype(float) - early[:, 4]) / norm[:, None]
            if (
                (
                    np.linalg.norm(
                        (actual.astype(float) - edit) / norm[:, None], axis=1
                    )
                    > 1e-5
                ).any()
                or (np.linalg.norm(relative, axis=1) > 0.10001).any()
                or np.max(abs(relative @ axis)) > 1e-5
                or np.max(abs((relative * early[:, 4]).sum(1) / norm)) > 1e-5
            ):
                raise ValueError("Invalid displacement")
            tail[:, 4] = new["tailQuery"][k].reshape(256, -1)
        _, part = rebuild(tail, labels, pairs, signed, axis, 0)
        same(new["latePart"][t], part.reshape(128, 2, 2), "late read")
        both = (part.min(1) > 1e-12) | (part.max(1) < -1e-12)
        agree = np.where(both, part.mean(1), 0.0)
        signal = (signed + agree * (1 - abs(signed))) if t else np.zeros_like(signed)
        for key, value in (
            ("agree", agree),
            ("signal", signal),
            ("delta", 0.02 * abs(signal)),
            ("dot", 0.02 * signal),
        ):
            same(new[key][t], value.reshape(128, 2, 1), key)
    x = new["logits"]
    local = np.where((group == 2)[:, None, None], x[6], x[5])
    pairs = [(x[0], old["logits"][0]), (x[13], local), (x[14], x[5])]
    errors = [np.max(abs(a.astype(float) - b)) for a, b in pairs] + [
        new["ordinaryError"].max()
    ]
    changes = [np.count_nonzero(choices(a) != choices(b)) for a, b in pairs] + [
        np.count_nonzero(new["ordinaryFirst"] != new["ordinaryLast"])
    ]
    return np.array(errors + changes)


def check(data, trial, raws, fixed):
    _, d = p.gain.relation(data)
    variant = data["historyIndex"][:, 3][data["order"]]
    for j, (new, old) in enumerate(raws):
        checks = verify_trace(data, new, old)
        same(fixed["checks"][j], checks, "physical comparisons")
        direct = external(
            new["hidden"],
            new["tail"],
            old["labels"][7:11],
            variant,
            d,
            new["axis"],
            new["logits"][0],
        )
        internal = np.stack(
            [choices(new["logits"][start : start + 4]) for start in (1, 5, 9)], axis=1
        )
        bank = np.concatenate((trial["bank"][j], trial["grid"][j], internal, direct), 1)
        same(fixed["bank"][j], bank, "reader votes", 0)
        if bool(fixed["passed"][j]) != (
            np.max(checks[:4]) <= 0.002 and not checks[4:].any()
        ):
            raise ValueError("Incorrect physical gate")


def report():
    fixed = io.load(p.DEST, PINS[7255])
    check(*p.inputs(), fixed)
    expected = audit(*score.inputs())
    compare(io.load(score.DEST, PINS[7256]), expected)
    return {
        "run": 7257,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, *p.BASES, 7255, 7256)],
        "layout": "Householder projection, marker reads, signed states and late writes, independent controls, localized inversion and repair, ordinary replay and all group omissions.",
    }, {
        "passed": fixed["passed"],
        "checks": fixed["checks"],
        "both": expected["both"],
        "matched": np.array([fixed["bank"].size, expected["group"].size]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
