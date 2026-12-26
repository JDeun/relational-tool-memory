"""R6439. Select fixed inputs and one-dimensional readouts outside each tool."""

import numpy as np
import rtm_repair_factor_score as score

mix = score.mix
PINS = mix.PINS
io = mix.io
DEST = mix.file(6439, "select")
CONTROLS = ("pure", "support", "threshold")


def reader(text, target):
    if not np.isfinite(text).all():
        raise ValueError("Nonfinite text score")
    winner = None
    best = -np.inf
    for k, x in enumerate(text):
        u = np.unique(x)
        # Endpoints predict constants even outside the training score range.
        cuts = np.r_[-np.inf, u[:-1] / 2 + u[1:] / 2, np.inf]
        raw = np.sign(x[:, None] - cuts)
        for sign in (1, -1):
            hits = target @ (sign * raw)
            j = hits.argmax()
            if hits[j] > best:
                best = hits[j]
                winner = (k, sign, cuts[j])
    return winner


def fit(active, text, train, target, table):
    # Only training ticket labels enter any of the three selections.
    y = target[train].astype(float)
    pure = table["pure"]
    support = np.flatnonzero(abs(table["delta"]) > 1e-15)
    dots = y @ active[train]
    pure_id = pure[dots[pure].argmax()]
    support_id = support[abs(dots[support]).argmax()]
    orient = 1 if dots[support_id] >= 0 else -1
    k, scale, cut = reader(text[:, train], y)
    return np.array([pure_id, support_id, orient, k, scale]), cut


def apply(active, text, params, cut):
    pure, idx, orient, k, scale = params
    return np.stack(
        [active[:, pure], orient * active[:, idx], scale * np.sign(text[k] - cut)]
    )


def select(active, text, target, fam, table):
    params = np.zeros((*active.shape[:3], 6, 5), int)
    cuts = np.empty(params.shape[:-1])
    votes = np.empty((*active.shape[:3], 3, len(target)), np.int8)
    np.testing.assert_array_equal(np.bincount(fam), np.full(6, 8))
    for m, s, j, f in np.ndindex(cuts.shape):
        x = active[m, s, j]
        t = text[m, j]
        use = fam == f
        p, c = fit(x, t, ~use, target, table)
        params[m, s, j, f] = p
        cuts[m, s, j, f] = c
        votes[m, s, j][:, use] = apply(x[use], t[:, use], p, c)
    return params, cuts, votes


def report():
    active, text = score.predictions()
    w = io.load(mix.DEST, PINS[6437])
    y = io.load(score.priority.DEST, PINS[6434])
    a = io.load(score.priority.data.DEST, PINS[6428])
    model = io.load(score.DEST, PINS[6438])
    target = 1.0 - 2 * y["topic"]
    params, cuts, votes = select(active, text, target, a["family"], w)
    signal = model["group"] @ w["sign"]
    corr = (votes @ target) / len(target)
    rate = 0.61375 + 0.21375 * corr[:, :, None] * signal[:, None, None]
    return {
        "run": 6439,
        "registration": mix.REG,
        "sources": [PINS[n] for n in (6418, 6428, 6433, 6434, 6437, 6438)],
        "controls": CONTROLS,
        "layout": "Model, seed, wording, excluded library, selection parameters (pure input, arbitrary input, orientation, text reader and polarity). Infinite cuts are constant predictions. Votes by control and ticket. Rate inserts drift group before wording.",
    }, {"params": params, "cuts": cuts, "votes": votes, "rate": rate}


if __name__ == "__main__":
    io.save(DEST, *report())
