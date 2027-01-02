"""R6799. Acquire checks on new trajectories and expose identical public inputs."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "3299765f022cd805035c57523b08802f1218e214"
MODELS = ("qwen", "gemma")
ARMS = (
    "internal",
    "prior",
    "calibrated",
    "paired",
    "flat",
    "off",
    "empty",
    "episode",
    "relation",
    "bad",
    "restored",
    "soft",
    "sharp",
    "hard",
    "conditional",
)
BANK = ("internal", "prior", "flat", "episode", "relation", "bad", "restored")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-centered-{label}.json"


DEST = file(6799, "data")


def acquire(w, parts, f):
    import rtm_repair_drift_trust as trust
    from rtm_repair_drift_belief import filter_trace

    t = w["ticket"]
    raw = parts[w["observed"]]
    q = (1 + np.tanh(f / 2)) / 2
    trace = trust.history(
        raw.sum(-1),
        q[t],
        w["offered"],
        w["explore"],
        w["coin"],
        trust.observer(w["damage"]),
    )
    s, r = trace["selected"], trace["reply"]
    np.testing.assert_array_equal(s >= 0, np.broadcast_to(w["offered"], s.shape))
    np.testing.assert_array_equal((s >= 0).sum(-1), np.full((2, 2, 16), 360))
    prob = filter_trace(s, r)
    weight = trust.correction(trace, prob)
    i, j, k = np.ogrid[:2, :2, :16]
    idx = (i[..., None], j[..., None], k[..., None], w["time"])
    h = raw[idx] * weight[idx][..., None]
    return {
        "selected": s,
        "reply": r,
        "weight": weight,
        "history": h.transpose(3, 0, 1, 2, 4, 5),
    }


def report():
    import rtm_repair_cautious_data as old

    bank = io.load(file(6798, "stream"), PINS[6798])
    parts = io.load(
        io.ROOT / "rtm-autoresearch-6412-prefix-repair-reweight-channel.json",
        PINS[6412],
    )["part"]
    display = io.load(old.DEST, PINS[6773])
    prompt = display["full"][96:144].reshape(-1)
    np.testing.assert_array_equal(
        display["row"][96:144], display["heldIndex"][display["language"], 1, 0]
    )
    focus = []
    rows = []
    for j, name in enumerate(MODELS):
        v = io.load(old.file(6777 + j, "apply-" + name), PINS[6777 + j])["features"][
            1, 0
        ]
        np.testing.assert_array_equal(v[:, 0, 4:6], v[:, 1, 4:6])
        f = v[:, 0, 4].astype(float)
        focus.append(f)
        rows.append(acquire(bank, parts, f))
    out = {k: np.stack([u[k] for u in rows]) for k in rows[0]}
    if out["history"].shape != (2, 48, 2, 2, 16, 2, 2) or len(set(prompt)) != 96:
        raise ValueError("Unbalanced samples")
    return {
        "run": 6799,
        "registration": REG,
        "sources": [PINS[n] for n in (6412, 6536, 6546, 6773, 6777, 6778, 6798)],
        "models": MODELS,
        "layout": "Two models, one second recovery instruction per language, 48 tickets. History by ticket, condition, population, path, source and channel. Recorded check and weight traces by model, condition, population, path and time. Only history, focus, order and prompt used by inference. No private outcome in this file.",
    }, {**out, "order": np.tile([0, 1], 48), "prompt": prompt, "focus": np.stack(focus)}


if __name__ == "__main__":
    io.save(DEST, *report())
