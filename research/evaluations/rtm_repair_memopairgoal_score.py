"""R7726. Separate record accuracy from relational utility and answer accuracy."""

import numpy as np
import rtm_repair_memopairgoal_policy as p
from rtm_repair_memodisplay_score import target
from rtm_repair_memodrift_score import interval

io, PINS = p.io, p.PINS
LOCK = "c145acf6cee8b8ba507a32f4909f9c625a54c414c206ca2f440fb5767a3d2d0a"
COMMIT = "6009bad7df93057e7b2f3fb7bbea74179ee8d522"
DEST = p.file(7726, "score")


def check(z):
    obs = z["observed"]
    mask = obs >= 0
    if not np.isin(obs, (-1, 0, 1)).all():
        raise ValueError("Bad response code")
    expected = np.broadcast_to(z["truth"][..., None, :], obs.shape)
    np.testing.assert_array_equal(obs[mask], expected[mask])
    np.testing.assert_array_equal(z["pick"][mask], expected[mask])
    np.testing.assert_array_equal(mask[:, :, ::2, :, 0], True)
    np.testing.assert_array_equal(mask[:, :, ::2, :, 1], z["double"])
    np.testing.assert_array_equal(mask[:, :, 1::2, :, 0], False)
    np.testing.assert_array_equal(mask[:, :, 1::2, :, 1], ~z["double"])
    q = z["estimate"]
    for i in range(4):
        np.testing.assert_array_equal(
            z["double"][..., i], q[..., i, 2 if i < 2 else 1] > q[..., i, 0] + 1e-12
        )
    a = z["reverse"]
    if (
        a[:, :, ::2].any()
        or (a[:, :, 1::2] & ~z["double"]).any()
        or a[..., [1, 2, 3, 4, 6]].any()
    ):
        raise ValueError("Unavailable reversal")
    np.testing.assert_array_equal(z["pick"][..., 4, :], z["pick"][..., 5, :])


def decode(vote, truth, pick, flip):
    if vote.shape != (2, 4, 1024, 24) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Malformed choices")
    world = truth @ np.array([2, 1])
    selected = pick @ np.array([2, 1])
    # Flipping either target bit negates the label, never the selected records.
    code = 4 * (world[..., None] ^ flip.astype(np.int8)) + selected
    tables = np.stack(
        [
            np.bincount(v.ravel(), minlength=16)
            for v in code.transpose(0, 3, 1, 2).reshape(-1, *code.shape[1:3])
        ]
    )
    tables = tables.reshape(len(world), pick.shape[-2], 4, 4) / np.prod(world.shape[1:])
    by_state = (
        (1 + target()[:, None, None, :, None] * vote.transpose(1, 0, 2, 3)[None]) / 2
    ).mean(3)
    return np.einsum("smtu,tubv->smbv", tables, by_state)


def evaluate(x, z):
    check(z)
    truth, pick, flip = z["truth"], z["pick"], z["reverse"]
    if truth.shape != (49, 256, 64, 2) or pick.shape != (49, 256, 64, 7, 2):
        raise ValueError("Expected 49 settings")
    correct = truth[..., None, :] == pick
    records = correct.all(-1)
    relation = (correct[..., 0] == correct[..., 1]) ^ flip
    restore = records.mean(1)
    parity = relation.mean(1)
    response = decode(x["vote"], truth, pick, flip)
    rp = records.mean(2)
    qp = relation.mean(2)

    def summary(ix):
        r = rp[ix]
        q = qp[ix]
        ci = np.stack([interval(q[..., 0] - q[..., i]) for i in range(1, 7)])
        rci = interval(r[..., 0] - r[..., 3])
        floor = (q[..., 0] - q[..., 4]).mean(1).min()
        answer = response[ix].mean(0)
        passed = (
            ci[3, 1] >= 0.005
            and ci[3, 0] > 0
            and ci[4, 1] > 0
            and rci[1] >= -0.01
            and (answer[0, :, 0] > answer[4, :, 0]).all()
        )
        return {
            "records": r.mean((0, 1)),
            "relations": q.mean((0, 1)),
            "ci": ci,
            "rci": rci,
            "answer": answer,
            "floor": floor,
            "passed": np.array(passed),
            "window": parity[ix][3::7, 32:48].mean((0, 1)),
            "early": z["double"][ix].mean((0, 1, 2)),
            "reversed": flip[ix].sum((0, 1, 2)),
            "hits": (flip[ix] & relation[ix]).sum((0, 1, 2)),
        }

    sets = [summary(s) for s in (slice(21), slice(21, None))]
    return dict(
        restore=restore,
        parity=parity,
        response=response,
        **{k: np.stack([s[k] for s in sets]) for k in sets[0]},
    )


def report():
    if LOCK != PINS[7725]:
        raise ValueError("Changed choices")
    return {
        "run": 7726,
        "registration": p.REG,
        "sources": [PINS[7722], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "21 original and 28 additional conditions. Paired path-level 95 percent intervals for relation recovery against policies 1..6. Record comparison against policy 3. Floor uses policy 4.",
    }, evaluate(io.load(p.src.file(7722, "policy"), PINS[7722]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
