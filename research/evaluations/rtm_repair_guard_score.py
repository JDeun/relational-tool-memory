"""R6648. Score conditional writes and shared decisions on the fixed screen."""

import numpy as np
import rtm_repair_guard_policy as policy
import rtm_repair_span_protect as prior

old = prior.score
data = policy.data
io = data.io
PINS = data.PINS
DEST = data.file(6648, "score")
FREEZE = "df7f289723e2fdbb519509cddc38c35bf79b5dc4"
MAIN = policy.MAIN


def score(v, null, active, ticket, edge, gold):
    shape = (2, 2, 3, 39, *ticket.shape[:-1])
    path, literal, loss, gain = (np.empty(shape) for _ in range(4))
    empty = np.empty((2, 2, 3, 2, *ticket.shape[:-1]))
    target = 1 - 2 * gold[ticket]
    for m in range(2):
        on = v[m, :, 0]
        raw = v[m, :, 1]
        before = raw[:, 1:2] == target
        for k, index in enumerate(policy.GATES):
            act = active[m, index, ticket]
            lit = active[m, index, ticket + 48]
            picked = np.where(act, on, on[:, 1:2])
            answer = np.where(lit, raw, raw[:, 1:2])
            if np.any((picked != on[:, 1:2]) & ~act) or np.any(
                (answer != raw[:, 1:2]) & ~lit
            ):
                raise ValueError("Inactive answer changed")
            right = answer == target
            path[m, :, k] = old.old.measure(picked, edge)
            literal[m, :, k] = right.mean(-1)
            loss[m, :, k] = (before & ~right).mean(-1)
            gain[m, :, k] = (~before & right).mean(-1)
            none = null[m, :, 0][:, ticket]
            empty[m, :, k, 0] = old.old.measure(np.where(act, none, on[:, 1]), edge)
            none = null[m, :, 1][:, ticket]
            empty[m, :, k, 1] = (
                (np.where(lit, none, raw[:, 1]) != target) & before[:, 0]
            ).mean(-1)
    np.testing.assert_allclose(
        literal, literal[:, :, :, 1:2] + gain - loss, atol=1e-14, rtol=0
    )
    return {
        "path": path,
        "literal": literal,
        "loss": loss,
        "gain": gain,
        "empty": empty,
    }


def compare(path, loss):
    rate = path.mean(-1)
    lost = loss.mean(-1)
    action = rate[:, :, :, MAIN] - rate[:, :, :, 0]
    reduce = lost[:, :, :, 0] - lost[:, :, :, MAIN]
    controls = np.stack(
        [
            rate[:, :, :, 1],
            *[np.take(rate, h, axis=3).max(3) for h in (policy.DIRECT, policy.FIXED)],
        ],
        -1,
    )
    lead = rate[:, :, :, MAIN, ..., None] - controls
    passed = lead >= np.array([0.03, 0.01, 0.01]) - 1.0e-12
    screen = np.stack([action >= -0.001 - 1.0e-12, reduce >= 0.05 - 1.0e-12], -1)
    return {
        "rate": rate,
        "lost": lost,
        "change": action,
        "reduction": reduce,
        "controls": controls,
        "lead": lead,
        "passed": passed,
        "screen": screen,
    }


def ordinary(active):
    general = []
    for j, name in enumerate(data.MODELS):
        u = io.load(data.file(6645 + j, "apply-" + name), PINS[6645 + j])
        mask = active[j, :, 96:]
        ix = np.array([0, 1, 2, 3, 6, 7, 4, 5])
        display = u["display"]
        cap = io.load(data.span.file(6620 + j, name), PINS[6620 + j])
        raw = cap["logits"][-48:].reshape(24, 2, 2)[np.arange(24)[:, None], display]
        roles = []
        for role in policy.prior.ROLES:
            logits = u[role + "_ordinary_logits"]
            np.testing.assert_array_equal(logits[:, 0], np.stack((raw, raw)))
            ans = prior.previous.assess(logits, display, mask[ix])
            roles.append(ans[:, [0, 4, 5]])
        general.append(np.stack(roles, 1))
    return np.stack(general)


def report():
    u = io.load(policy.DEST, PINS[6647])
    ids = io.load(policy.prior.replica.trust.DEST, PINS[6591])["ticket"][
        list(policy.prior.CONDITIONS)
    ]
    active = io.load(old.gate.DEST, PINS[6622])["active"]
    edge = io.load(old.old.DEST, PINS[6596])["edge"][list(policy.prior.CONDITIONS)]
    target = io.load(prior.previous.DEST, PINS[6598])["literalGold"][:, 0]
    res = score(u["choice"], u["null"], active, ids, edge, target)
    earlier = io.load(old.DEST, PINS[6628])
    control = io.load(prior.DEST, PINS[6629])
    for k, saved in [
        ("path", earlier["path"]),
        ("loss", control["loss"]),
        ("literal", control["path"]),
    ]:
        np.testing.assert_array_equal(
            res[k][:, :, :, :35], np.take(saved, policy.GATES, axis=2)
        )
    return {
        "run": 6648,
        "registration": data.REG,
        "freeze": FREEZE,
        "heads": policy.HEADS,
        "gates": ["mean", "on", "off"],
        "sources": [
            PINS[n]
            for n in (6591, 6596, 6598, 6620, 6621, 6622, 6628, 6629, 6645, 6646, 6647)
        ],
        "layout": "Model, seed, activation, reader, condition, population, trajectory. Loss is the fraction of all requests where the original literal answer was correct and is now wrong. Empty retains base and intent but no evidence, with reward and literal loss instead of the reader axis. Screen requires action within 0.1 pp, and 5 pp fewer lost answers.",
    }, {**res, **compare(res["path"], res["loss"]), "ordinary": ordinary(active)}


if __name__ == "__main__":
    io.save(DEST, *report())
