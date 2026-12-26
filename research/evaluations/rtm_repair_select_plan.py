"""R6113. Freeze all thirteen policies and the independent repair-copy comparison."""

import numpy as np
import rtm_repair_select_data as data
import rtm_repair_select_run as runner
import rtm_repair_source_plan as prior

PINS = data.PINS
io = data.io
DEST = data.file(6113, "select-plan")
ARMS = (
    *prior.ARMS,
    "select",
    "selectLexical",
    "selectProjection",
    "selectLogistic",
    "selectOutside",
)
READERS = prior.READERS
WORLDS = prior.WORLDS


def combine(p, mode):
    if (
        p.shape != (8, 12, 4)
        or mode.shape != (12, 4)
        or not np.isin(mode, [0, 1, 2]).all()
    ):
        raise ValueError("Wrong reader or mode")
    joint = p[[0, 4, 5, 6, 7]]
    episode = p[[1, 4, 4, 4, 4]]
    gated = np.where(mode == 2, joint, np.where(mode == 1, episode, p[3]))
    return np.concatenate([p, gated])


def read(i, a, slopes):
    v = prior.forecasts(i, a, slopes, cohort=data, data_id=6110, tag="select")
    name = data.MODELS[i]
    raw = io.load(data.file(6111 + i, "select-" + name), PINS[6111 + i])
    mode = raw["mode"]
    sim = runner.matches(a["messages"][:, :2], a["messages"][:, 2:])
    np.testing.assert_array_equal(sim, raw["similarity"])
    np.testing.assert_array_equal(
        mode, runner.route(sim, raw["signals"][:, 1].reshape(12, 4))
    )
    for key in ("selectedStates", "selectedScores"):
        np.testing.assert_array_equal(raw[key][0], raw[key][2])
    scores = raw["written"][np.array([3, 1, 0])[mode.ravel()], np.arange(48)]
    np.testing.assert_allclose(scores, raw["selectedScores"][0], rtol=0, atol=1e-5)
    prob = combine(v["prob"], mode)
    ordinary = prior.ordinary.measure(*raw["general_logits"][:2], raw["ordinaryRouted"])
    return {
        **v,
        "prob": prob,
        "buy": prior.old.purchase(prob),
        "mode": mode,
        "selectedChanged": (raw["selectedStates"][0] != raw["selectedStates"][1]).any(
            (-2, -1)
        ),
        "ordinaryMode": raw["ordinaryMode"],
        "routedOrdinary": np.stack(
            [ordinary[k] for k in ("count", "flipCount", "lostCount", "gainedCount")]
        ),
    }


def copies(paired, messages):
    separate, damage = prior.patterns()
    left, right = paired.swapaxes(0, 1)
    p, q = [
        np.where(damage[:, None, :], x[:, :, None], y[:, :, None])
        for x, y in ((right, left), (left, right))
    ]
    history = messages[None, :, :2]
    cards = np.where(
        damage[:, None, :, None], history[:, :, None, ::-1], history[:, :, None, :]
    )
    selected = prior.select(p[:, 0], q[:, 0], separate)
    return {"cards": cards, "p": p, "q": q, "selected": selected, "separate": separate}


def report():
    a = io.load(data.DEST, PINS[6110])
    slopes = io.load(prior.old.DEST, PINS[6084])["slope"]
    rows = [read(i, a, slopes[i]) for i in range(2)]
    v = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    alignment = copies(v["paired"], a["messages"])
    fixed = np.broadcast_to(v["buy"][:, 3:4], v["buy"].shape)
    return {
        "run": 6113,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6082, 6083, 6084, 6110, 6111, 6112)],
        "arms": ARMS,
        "worlds": WORLDS,
        "readers": READERS,
        "layout": "Original eight readers then five routed policies. Each buys one inspection and is separately matched to the off reader. For alignment all readers share the joint inspection. No query target or selected outcome.",
    }, {**v, **alignment, "fixed": fixed}


if __name__ == "__main__":
    io.save(DEST, *report())
