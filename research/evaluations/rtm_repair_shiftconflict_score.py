"""R7262. Separate changed decisions, rescues and regressions by final receipt."""

import numpy as np
import rtm_repair_queryshift_score as prior
import rtm_repair_shiftconflict_policy as p

src, io, PINS = p.src, p.io, p.PINS
LOCK = "8269414496c584194ac89ef39e6173592b83a521c0b56ffd1dcb19ca0b18cff2"
COMMIT = "8c0c3563cb81147b2b17644328e07d69f31b25ca"
DEST = p.file(7262, "score")
GAPS = (
    "original",
    "shift",
    "fusion",
    "lateIfTriggered",
    "reverseIfTriggered",
    "fixedDirect",
    "matchedDirect",
)


def integrate(index, bank, state, mass, original, trigger):
    w = p.original.dev.probabilities(mass).reshape(-1)
    code = state[..., index[:, 0] * 2 + index[:, 1]].reshape(-1, 128)
    block = (index[:, 0] == np.arange(8)[:, None]) / 16
    groups = []
    changes = []
    if (
        original.shape != (2, *state.shape[:-1], 128)
        or trigger.shape != original.shape
        or trigger.dtype.kind != "b"
        or not np.isin(original, (0, 1, 2)).all()
    ):
        raise ValueError("Invalid ticket actions")
    for j, pair in enumerate(((68, 86, 88), (68, 95, 98))):
        mass_by_mode = original[j].reshape(-1, 128) + 3 * trigger[j].reshape(-1, 128)
        event = 6 * code + mass_by_mode
        joint = np.stack([w @ (event == z) for z in range(24)]).reshape(4, 6, 128)
        y = bank[j]
        base = y[:, [13, 45, 46]]
        # Gather all five internal readers while retaining the original
        # action on a triggered path for comparison to the counterfactual.
        readers = []
        for extra in (150, None, 149, 151):
            alt = (
                base
                if extra is None
                else np.broadcast_to(y[:, extra : extra + 1], base.shape)
            )
            readers.append(np.concatenate((base, alt), axis=1))
        readers.append(np.broadcast_to(y[:, 150:151], joint.shape))
        sign = 0.5 - index[:, 2]
        hit = 0.5 + sign * np.stack(readers, axis=2)
        own = np.einsum("fkt,fkrt->rt", joint, hit)
        before = (0.5 + sign * y[:, list(pair)]) * joint[:, :3]
        after = (0.5 + sign * y[:, 152:]) * joint[:, 3:].sum(1, keepdims=True)
        direct = before.sum((0, 1)) + after.sum(0)
        groups.append(block @ np.vstack((own, direct)).T)
        diff = hit[:, :, 0] - hit[:, :, 1]
        terms = np.stack(
            [
                np.broadcast_to((np.arange(6) >= 3)[None, :, None], joint.shape),
                diff != 0,
                diff.clip(min=0),
                (-diff).clip(min=0),
            ]
        )
        detail = (terms * joint).sum((2, 3)) / 128
        changes.append(np.stack([detail[:, 0], detail[:, 1:].sum(1)]))
    return np.stack(groups, 1), np.stack(changes)


def evaluate(groups, changes, static, passed):
    a = prior.base.subsets(groups)
    b = prior.base.subsets(static)
    best = b[..., (*prior.base.DIRECT, *range(152, 395))].max(-1)
    ref = np.stack(
        (
            a[..., 1],
            a[..., 4],
            b[..., 46],
            a[..., 2],
            a[..., 3],
            best,
            a[..., 5:].max(-1),
        ),
        -1,
    )
    delta = a[..., 0, None] - ref
    accepted = (delta[0] >= 0.01 - 1e-12) & (delta[1:].min(0) > 1e-12) & passed[:, None]
    return {
        "group": groups,
        "changes": changes,
        "delta": delta,
        "accepted": accepted,
        "both": np.asarray(accepted.all()),
    }


def inputs():
    if PINS[7261] != LOCK:
        raise ValueError("Changed trigger")
    frozen = io.load(p.DEST, LOCK)
    state = io.load(prior.p.old.DEST, PINS[7231])["stopState"][..., 1, :]
    bank = io.load(prior.p.DEST, PINS[7255])["bank"]
    mass = io.load(p.original.dev.cal.file(7160, "score"), PINS[7160])["mass"][1]
    index = io.load(src.DEST, PINS[7252])["index"]
    static = io.load(prior.DEST, PINS[7256])["group"][:, 1]
    passed = io.load(src.file(7257, "verify"), PINS[7257])["passed"]
    return (
        (index, bank, state, mass, frozen["original"], frozen["trigger"]),
        static,
        passed,
    )


def report():
    args, static, passed = inputs()
    return {
        "run": 7262,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7231, 7252, 7255, 7256, 7257, 7261)],
        "freeze": LOCK,
        "commit": COMMIT,
        "gaps": GAPS,
        "layout": "Group columns are triggered shift, original, triggered late, triggered reverse, unconditional shift and 243 matched controls. Changes are total-mass contributions of trigger, changed vote, gain and loss by model and final state (correct, at least one error).",
    }, evaluate(*integrate(*args), static, passed)


if __name__ == "__main__":
    io.save(DEST, *report())
