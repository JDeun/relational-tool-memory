"""R6815. Replay the joint hazard state, explicit controls and five period scores."""

import numpy as np
import rtm_repair_hazard_stream as src
import rtm_repair_outcome_verify as prior

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6815, "verify")
READERS = (
    "learned",
    "static",
    "h0",
    "h1024",
    "h256",
    "h64",
    "past",
    "prompt",
    "noInverse",
    "perRequest",
    "cue",
    "repeat",
)
HAZARDS = (0.0, 1 / 1024, 1 / 256, 1 / 64)
SCENARIOS = ("A", "B", "C", "D", "E")
TIME = 313
PUBLIC = ("ticket", "style", "q", "x", "y", "action")
TOL = 6e-8
EQUAL = np.testing.assert_array_equal


def signs(v):
    return np.where(abs(v) <= 1e-12, 0, np.sign(v)).astype(np.int8)


def replay(p, ticket, style, q, x, y, action, bit):
    """One panel of observed data. Transition does not move between hazard classes."""
    if (
        style.shape != ticket.shape
        or style.dtype.kind not in "iu"
        or not np.isin(style, range(8)).all()
    ):
        raise ValueError("Unexpected instruction code")
    other, _ = prior.replay(p, ticket, q, x, y, action, bit)
    p, q, x, y = (v.astype(float, copy=False) for v in (p, q, x, y))
    m, s, g, k, times = q.shape
    shape = (m, s, len(x), g, k)
    choice = np.empty((m, 12, *shape[1:], times), np.int8)
    choice[:, 6:10] = other[:, [2, 3, 5, 6]]
    hazard = np.empty((*shape, times, 4))
    trust = np.empty((*shape, times, 3))
    joint = np.full((*shape, 4, 3), 1 / 12)
    transition = np.stack([(1 - h) * np.eye(3) + h / 3 for h in HAZARDS])
    cache = np.full((m, s, g, k, p.shape[1], 8), np.nan)
    group, path = np.ogrid[:g, :k]
    for t in range(times):
        keys = ticket[..., t]
        prompt = q[..., t]
        index = (slice(None), slice(None), group, path, keys, style[..., t])
        first = cache[index]
        same = np.isnan(first) | (first == prompt)
        cache[index] = np.where(np.isnan(first), prompt, first)
        old = np.broadcast_to(p[:, keys][:, None], prompt.shape)
        signal = np.stack((old, 1 - old, prompt), axis=-1)[:, :, None]
        ox, oy = x[..., t], y[..., t]
        evidence = signal * ox[..., None] - (1 - signal) * oy[..., None]
        hz = joint.sum(-1)
        mix = joint.sum(-2)
        if (hz <= 0).any() or not np.isfinite(joint).all():
            raise ValueError("Unrepresentable joint posterior")
        hazard[..., t, :] = hz
        trust[..., t, :] = mix
        per_rate = joint / hz[..., None]
        scores = (per_rate * evidence[..., None, :]).sum(-1)
        choice[:, 0, ..., t] = signs((mix * evidence).sum(-1))
        choice[:, 1, ..., t] = signs(scores.mean(-1))
        choice[:, 2:6, ..., t] = np.moveaxis(signs(scores), -1, 1)
        agree = old * prompt + (1 - old) * (1 - prompt)
        choice[:, 10, ..., t] = signs(
            agree[:, :, None] * evidence[..., 0]
            + (1 - agree[:, :, None]) * evidence[..., 1]
        )
        choice[:, 11, ..., t] = signs(
            np.where(same[:, :, None], evidence[..., 0], evidence[..., 1])
        )
        # Update the joint 4 x 3 hidden state only after all readers have acted.
        success = 0.61375 + 0.21375 * action[..., t, None] * evidence
        like = np.where(bit[None, :, None, ..., t, None] == 1, success, 1 - success)
        filtered = joint * like[..., None, :]
        propagated = np.einsum("...hi,hij->...hj", filtered, transition)
        joint = propagated / propagated.sum((-1, -2), keepdims=True)
    EQUAL(choice[:, 2], other[:, 1])
    EQUAL(choice[:, 5], other[:, 0])
    return choice, hazard, trust


def periods(choice, edge, start, stop):
    """Compute the expected value separately on each path's own interval."""
    if (
        choice.ndim != 7
        or choice.shape[-1] != 720
        or edge.shape != (choice.shape[2], *choice.shape[-3:])
        or start.shape != choice.shape[-3:-1]
        or stop.shape != start.shape
        or start.dtype.kind not in "iu"
        or stop.dtype.kind not in "iu"
        or not ((0 < start) & (start < stop) & (stop < 720)).all()
        or not np.isfinite(edge).all()
        or abs(edge).max() > 1 + 1e-12
        or not np.isin(choice, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid interval, action or utility")
    out = np.empty((*choice.shape[:-1], 5))
    for g, k in np.ndindex(start.shape):
        a, b = start[g, k], stop[g, k]
        plus = 0.61375 + 0.21375 * edge[None, None, :, None, g, k].astype(float)
        vote = choice[..., g, k, :]
        values = np.where(vote > 0, plus, np.where(vote < 0, 1.2275 - plus, 0.61375))
        for i, (lo, hi) in enumerate(((0, a), (a, b), (b, 720), (0, 720), (a, 720))):
            out[..., g, k, i] = values[..., lo:hi].mean(-1)
    return out


def check(p, bank, u, g):
    args = (p, *(bank[key] for key in PUBLIC))
    bit = bank["bit"]
    clean, hazard, trust = replay(*args, bit)
    alt = bit.copy()
    alt[..., TIME] = 1 - alt[..., TIME]
    bad, bh, bt = replay(*args, alt)
    EQUAL(clean[..., : TIME + 1], bad[..., : TIME + 1])
    EQUAL(hazard[..., : TIME + 1, :], bh[..., : TIME + 1, :])
    EQUAL(trust[..., : TIME + 1, :], bt[..., : TIME + 1, :])
    EQUAL(bad[:, [6, 7, 10, 11]], clean[:, [6, 7, 10, 11]])
    for key, expected in (
        ("choice", clean),
        ("badChoice", bad),
        ("fixedChoice", clean),
    ):
        if u[key].dtype != np.int8 or u[key].shape != expected.shape:
            raise ValueError("Invalid saved choices")
        EQUAL(u[key], expected)
    restored = (u["choice"] == u["fixedChoice"]).all(-1)
    if u["restored"].dtype.kind != "b":
        raise ValueError("Expected restoration indicators")
    EQUAL(u["restored"], restored.all(1))
    errors = {}
    for key, reconstructed in (("hazard", hazard), ("trust", trust)):
        obs = u[key]
        if (
            obs.dtype.kind != "f"
            or obs.shape != reconstructed.shape
            or not np.isfinite(obs).all()
            or obs.min() < 0
            or obs.max() > 1
        ):
            raise ValueError("Invalid saved mixture")
        np.testing.assert_allclose(obs, reconstructed, atol=TOL, rtol=0)
        np.testing.assert_allclose(obs.sum(-1, dtype=float), 1.0, atol=TOL, rtol=0)
        errors[key + "Error"] = abs(reconstructed - obs).max((-1, -2))
    expected = periods(clean, g["edge"], g["start"], g["stop"])
    if g["path"].shape != expected.shape or not np.isfinite(g["path"]).all():
        raise ValueError("Incomplete path grades")
    np.testing.assert_allclose(expected, g["path"], atol=1e-12, rtol=0)
    return {
        **errors,
        "pathError": abs(expected - g["path"]).max(-1),
        "restored": restored,
        "changed": (clean != bad).sum(-1),
    }


def report():
    if (
        tuple(src.READERS) != READERS
        or tuple(src.HAZARDS) != HAZARDS
        or tuple(src.SCENARIOS) != SCENARIOS
        or src.TIME != TIME
    ):
        raise ValueError("Changed hazard protocol")
    p = io.load(src.old.src.DEST, PINS[6806])["p"]
    w = io.load(src.DEST, PINS[6812])
    u = io.load(src.file(6813, "policy"), PINS[6813])
    g = io.load(src.file(6814, "score"), PINS[6814])
    shape = (2, 2, 16, 720)
    if (
        p.shape != (2, 48)
        or any(w[k].shape != shape for k in ("ticket", "style", "action"))
        or any(w[k].shape != (2, 2, 2, 16, 720) for k in ("x", "y"))
        or w["q"].shape != (2, 2, 5, 2, 16, 720)
        or w["bit"].shape != (2, 5, 2, 16, 720)
        or g["edge"].shape != w["bit"].shape
        or g["path"].shape != (2, 2, 12, 5, 2, 2, 16, 5)
        or any(g[k].shape != shape[:-1] for k in ("start", "stop"))
        or any(
            u[k].shape != (2, 2, 12, 5, 2, 2, 16, 720)
            for k in ("choice", "badChoice", "fixedChoice")
        )
        or u["restored"].shape != (2, 2, 5, 2, 2, 16)
        or u["hazard"].shape != (2, 2, 5, 2, 2, 16, 720, 4)
        or u["trust"].shape != (2, 2, 5, 2, 2, 16, 720, 3)
    ):
        raise ValueError("Unexpected panel or reader dimensions")
    rows = []
    for i in range(2):
        bank = {k: w[k][i] for k in (*PUBLIC, "bit")}
        public = {
            k: u[k][i]
            for k in (
                "choice",
                "badChoice",
                "fixedChoice",
                "hazard",
                "trust",
                "restored",
            )
        }
        scores = {k: g[k][i] for k in ("edge", "start", "stop", "path")}
        rows.append(check(p, bank, public, scores))
    out = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    return {
        "run": 6815,
        "registration": REG,
        "sources": [PINS[n] for n in (6806, 6812, 6813, 6814)],
        "freeze": PINS[6813],
        "readers": READERS,
        "scenarios": SCENARIOS,
        "layout": (
            "Panel, model, reader, scenario, damage, population and trajectory. Restored "
            "requires the entire signed trajectory after correction. Changed counts choices "
            "affected by the step-313 bit reversal. PathError takes the maximum over five periods. "
            "HazardError and TrustError omit reader and maximize over time and components."
        ),
    }, {
        **out,
        "maxHazardError": out["hazardError"].max(),
        "maxTrustError": out["trustError"].max(),
        "maxPathError": out["pathError"].max(),
        "passed": np.asarray(out["restored"].all()),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
