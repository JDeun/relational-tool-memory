"""R7129. Decide when to intervene with an orientation likelihood learned on other tools."""

import numpy as np
import rtm_repair_noisyaudit_policy as old
import rtm_repair_orientfit_fit as fit

REG, io, PINS = fit.REG, fit.io, fit.PINS
POLICIES = (*old.POLICIES, "learnedHard", "learnedSelective", "learnedAdaptive")
READERS = old.READERS
EPS = 1e-12


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-orientuse-{label}.json"


DEST = file(7129, "policy")


def infer(history, gram, labels, alpha):
    # Reorder *visible* outcomes by signed receipt, not by the unseen world.
    idx = np.arange(4)
    if (
        history.shape != (64, 2)
        or gram.shape != (16, 4, 4, 4)
        or labels.shape != (4, 64)
    ):
        raise ValueError("Expected paired signed histories")
    values = []
    for marks in labels.reshape(4, 16, 4):
        if not np.isin(marks, (-1, 1)).all() or not np.array_equal(
            marks[:, :2], -marks[:, 2:]
        ):
            raise ValueError("Unpaired labels")
        order = np.where(marks[:, :2] < 0, 2, 0) + idx[:2]
        rows = np.hstack([order, order ^ 2])
        reordered = np.stack(
            [g[:, r][:, :, r] for g, r in zip(gram, rows, strict=True)]
        )
        values.append(1 / (1 + np.exp(-(fit.orientation(reordered) @ alpha))))
    return np.stack(values)


def update(q, v, r):
    h = old.STATES[:4]
    likelihood = np.where(h[:, 0] == h[:, 1], q, 1 - q)
    weights = np.array([7, 1, 1, 1]) * likelihood * np.where(h[:, v] == r, 4, 1)
    keep = weights @ (h == 1) / weights.sum()
    hard = np.where(keep >= 0.5 - EPS, 1, -1)
    selective = np.where(keep >= 0.75 - EPS, 1, np.where(keep <= 0.25 + EPS, -1, 0))
    route = np.ones(2, int)
    if q <= 0.5 + EPS:
        route[v] = r
        route[1 - v] = -r if q < 0.5 - EPS else 0
    return np.stack([hard, selective, route]), keep


def readers(fixed, fresh):
    bank = old.bank(fixed)
    if not fresh:
        return bank
    strength = fixed["signal"]
    off = fixed["values"][:, 0]
    raw = (
        off[:, None, None, :]
        + strength[None, :, None, :] * np.array([1, 4, 16, 64])[None, None, :, None]
    )
    fused = np.concatenate(
        [np.broadcast_to(strength[None, :, None, :], (2, 8, 1, 128)), raw], 2
    )
    other = np.concatenate(
        [fit.vote(fused), np.broadcast_to(bank[:, 8:9, 13:14], (2, 1, 5, 128))], 1
    )
    return np.concatenate([bank, other], 2).astype(np.int8)


def choices(data, fixed, alpha, fresh=False):
    history, example = data["historyExample"], data["example"]
    slot = data["index"][:, :2] @ np.array([2, 1])
    variant = data["historyIndex"][:, 3]
    labels = fixed["labels"][:4]
    c = np.stack(
        [
            old.old.consistency(
                history, data["historyIndex"][:, :2].copy(), variant, row
            )
            for row in labels
        ]
    )
    past, live = old.replies(history, example, slot)
    edits, signal, _ = old.actions(
        history, example, slot, labels, variant, c, fixed["readers"][:4, -1], past, live
    )
    prob = infer(history, data["gram"], labels, alpha)
    changes = np.empty((4, 2, 2, 3, 16, 2), np.int8)
    post = np.empty((4, 2, 2, 16, 2))
    for w, v, b, k in np.ndindex(4, 2, 2, 16):
        rows = np.arange(4 * k, 4 * k + 4)
        row = rows[(variant[rows] == v) & (labels[w, rows] == 1)].item()
        r = 1 if history[row, 1] == past[k, v, b] else -1
        changes[w, v, b, :, k], post[w, v, b, k] = update(prob[w, k], v, r)
    edits = np.concatenate([edits, changes], 3)
    extra = np.zeros((4, 2, 2, 3, 128), np.int8)
    extra[:, :, :, 2] = signal[:, :, :, 1] * (prob[:, None, None, slot] > 0.5 + EPS)
    override = np.concatenate([signal, extra], 3)
    final = old.STATES[:4, None, None, None, None, :] * edits
    match = (final[..., None, :] == old.STATES).all(-1)
    if not (match.sum(-1) == 1).all():
        raise ValueError("Unknown stored state")
    state = match.argmax(-1)
    bank = readers(fixed, fresh)
    decision = np.empty((2, 4, 2, 2, 11, bank.shape[2], 128), np.int8)
    for j in range(9):
        np.copyto(
            decision,
            bank[:, j, None, None, None, None, :, :],
            where=(state[..., slot] == j)[None, ..., None, :],
        )
    decision = np.where(
        override[None, ..., None, :] != 0, override[None, ..., None, :], decision
    )
    return {
        "q": prob,
        "posterior": post,
        "conflict": c,
        "action": edits,
        "state": state,
        "live": override != 0,
        "decision": decision,
        "historyReply": past,
        "liveReply": live,
        "mix": old.old.MIX,
        "noise": old.NOISE,
        "passed": fixed["passed"],
    }


def report():
    fixed = io.load(old.prev.DEST, PINS[7120])
    data = io.load(old.prev.src.DEST, PINS[7117])
    alpha = io.load(fit.DEST, PINS[7126])["alpha"]
    out = choices(data, fixed, alpha)
    prior = io.load(old.DEST, PINS[7123])
    if not np.array_equal(out["decision"][:, :, :, :, :8], prior["decision"]):
        raise ValueError("Control policy changed")
    return {
        "run": 7129,
        "registration": REG,
        "sources": [PINS[i] for i in (7117, 7120, 7123, 7126)],
        "methods": POLICIES,
        "readers": READERS,
        "layout": "R7123 plus three policies using the frozen orientation fit. q by world and slot. Posterior by world, inspected input, response, slot and label. Decision by backbone, world, inspected input, response, policy, reader, ticket. Previous controls must agree exactly.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
