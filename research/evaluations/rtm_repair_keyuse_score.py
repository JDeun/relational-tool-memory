"""R7394. Does the pre-question memory alter a new semantic choice?"""

import numpy as np
import rtm_repair_keyuse_policy as p

io, PINS, src, EPS = p.io, p.PINS, p.src, p.EPS
LOCK = "596fa005571b7394184c030807197a9fc1df596dd8bf994a5dda4b2f164f3bc7"
COMMIT = "11118cf3aa7f09dd389fc0ed0541de70c53a7356"
DEST = src.file(7394, "score")


def end_to_end(route, truth, votes, cross, allow):
    env = p.guard.environments()
    a, b, e = env.T
    c = (1 - a - b) / 2
    history = np.stack((a, b, c, c), axis=1)
    inspection = np.stack((1 - e, e), axis=1)
    selected = p.guard.law(env) @ allow
    policy = np.stack((np.zeros_like(selected), selected), 1)
    tickets = route[64::2, 4]
    objects = 1 - 2 * route[64::2, 2]
    # Every latent rule, past state and first answer is integrated explicitly.
    out = np.zeros((len(votes), 12, 2, 128, 5))
    for world, h, flip in np.ndindex(2, 4, 2):
        prob = history[:, h] * inspection[:, flip] / 2
        sign = truth[world, tickets] * objects
        key = cross[tickets, h ^ world, flip ^ world]
        lookup = votes[:, np.arange(128)[:, None], (key < 0).astype(int)]
        credit = 0.5 + 0.5 * sign[None, :, None, None] * lookup
        mix = (
            credit[:, :, 0][:, None, None]
            + policy[None, :, :, None, None]
            * (credit[:, :, 1] - credit[:, :, 0])[:, None, None]
        )
        out += prob[None, :, None, None, None] * mix
    return out.reshape(len(votes), 12, 2, 32, 2, 2, 5).mean((3, 5))


def gates(clean, passed):
    diff = clean[..., 3, None] - clean[..., :3]
    avg = diff.mean((1, 2))
    languages = diff.mean(1)
    omitted = (avg[:, None] * 32 - diff.mean(2)) / 31
    good = (
        (avg >= np.array([0.05, 0.01, 0.01]) - EPS)
        & (omitted.min(1) > EPS)
        & passed[:, None]
    )
    used = good[:, 0] & (languages[..., 0].min(1) > EPS)
    return {
        "gaps": avg,
        "languages": languages,
        "used": used,
        "internal": used & good[:, 1:].all(1),
    }


def evaluate(route, truth, z):
    target = (1 - 2 * route[64::2, 2, None]) * np.array([1, -1])
    credit = 0.5 + 0.5 * z["votes"][:, 32:] * target[None, :, :, None]
    clean = credit.reshape(2, 32, 2, 2, 2, 5).mean((3, 4))
    all_scores = (
        (0.5 + 0.5 * z["variants"][:, :, 32:] * target)
        .reshape(2, 9, 32, 2, 2, 2)
        .mean((2, 4, 5))
    )
    end = end_to_end(route, truth, z["votes"][:, 32:], z["cross"], z["allow"])
    return {"clean": clean, "all": all_scores, "end": end, **gates(clean, z["passed"])}


def inputs():
    if LOCK != PINS[7393]:
        raise ValueError("Changed selection")
    d = io.load(src.DEST, PINS[7390])
    truth = io.load(src.prior.DEST, PINS[7369])["truth"]
    return d["route"], truth, io.load(p.DEST, LOCK)


def report():
    return {
        "run": 7394,
        "registration": p.REG,
        "sources": [PINS[7369], PINS[7390], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Clean by model, item pair, language, method. All 9 variants by model and language. End by model, environment, fixed or guard, language and method. Method order neutral, explicit key, neutral ridge, selected internal, reversed internal.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
