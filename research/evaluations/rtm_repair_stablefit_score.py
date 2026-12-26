"""R7307. Score a display-local stability gate and the best possible two-action read."""

import numpy as np
import rtm_repair_grounded_score as old
import rtm_repair_stablefit_policy as p

io, PINS = p.io, p.PINS
LOCK = "50cf2db8b3343984a611f15346316f4fa22746041dd2de1a2803c071d92fbc38"
COMMIT = "a349587c1bf12b7d5ba5ba190aa3d4ccd2e70893"
DEST = p.file(7307, "score")


def upper(logits, index):
    score = logits.astype(float) @ np.array([1, -1])
    result = []
    for a, b in np.ndindex(2, 2):
        net = score[5 + 4 * a : 9 + 4 * a, :, 0] - score[5 + 4 * b : 9 + 4 * b, :, 1]
        result.append(0.5 + p._vote(net) * (0.5 - index[:, 2]))
    return np.max(result, axis=0)


def clean(index, f):
    # Two display-local predictions per question, counted with half mass each.
    sign = (0.5 - index[:, 2, None]) * np.array([1, -1])
    active = f["stable"][:, 0]
    out = []
    for mask in (np.ones_like(active), active, ~active):
        a = mask.sum((1, 2))
        scores = [a]
        for x in (f["ordinaryProjection"], f["scores"][:, 0, 0]):
            scores.append(((0.5 + p._vote(x) * sign) * mask).sum((1, 2)))
        out.append(np.stack(scores, axis=-1) / 2)
    return np.stack(out, 1)


def summarize(group, oracle, passed):
    if (
        group.shape != (8, 2, 498)
        or oracle.shape != (2,)
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
        or not ((group >= -1e-12) & (group <= 1 + 1e-12)).all()
    ):
        raise ValueError("Invalid stability gate")
    a = p.prior.prev.base.subsets(group)
    delta = a[..., 0, None] - a[..., 1:]
    required = np.full(497, 0.01)
    required[2] = 0.03
    ok = (delta[0] >= required - 1e-12) & (delta[1:].min(0) > 1e-12) & passed[:, None]
    bound = oracle - a[0, :, 10:254].max(1)
    if (oracle + 1e-12 < a[0, :, 0]).any():
        raise ValueError("Selector exceeded upper bound")
    return {
        "group": group,
        "oracle": oracle,
        "bound": bound,
        "delta": delta,
        "accepted": ok,
        "both": np.array(ok.all()),
    }


def integrate(index, f, mass, logits):
    previous = old.integrate(
        index,
        {
            "raw": f["old"],
            "stages": f["stages"],
            "passed": f["passed"],
            "use": f["use"],
            "calls": f["calls"],
        },
        mass,
    )["group"]
    w = p.prior.prev.dev.probabilities(mass).ravel()
    sign = 0.5 - index[:, 2]
    freq = []
    counts = []
    oracle = []
    slot = index[:, :2] @ [2, 1]
    stages = f["stages"].reshape(-1, 16, 8)[:, slot]
    for j in range(2):
        z = f["votes"][j]
        ref = f["old"][j, stages[..., 0], np.arange(128), 0]
        rates = f["actions"][j].mean((2, 3)) @ w
        freq.append([*rates, w @ (z[..., 0] != ref).mean(1)])
        answer = np.concatenate(
            [np.einsum("p,ptc->tc", w, z), (w @ f["small"][j])[:, None]], 1
        )
        credit = 0.5 + answer * sign[:, None]
        counts.append(np.stack([credit[index[:, 0] == i].mean(0) for i in range(8)]))
        ceiling = upper(logits[j], index)
        oracle.append(w @ ceiling[stages[..., 3] - 5, np.arange(128)].mean(1))
    now = np.stack(counts, 1)
    group = np.concatenate([now[..., [0, -1]], previous, now[..., 1:-1]], axis=-1)
    return {
        **summarize(group, np.array(oracle), f["passed"]),
        "freq": np.array(freq),
        "clean": clean(index, f),
    }


def inputs():
    if LOCK != PINS[7306]:
        raise ValueError("Changed selections")
    data, _, _, raws = p.prior.inputs()
    mass = io.load(p.prior.old.cal.file(7160, "score"), PINS[7160])["mass"][1]
    return data["index"], io.load(p.DEST, LOCK), mass, [r["logits"] for r in raws]


def report():
    return {
        "run": 7307,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7300, 7301, 7302, 7306)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Stable, opposite, 252 previous columns and 244 matched direct. Rates complement/primary use and vote changes. Clean rows all/stable/unstable, columns mass, raw and learned correct. Upper bound for two writes vs strongest previous direct.",
    }, integrate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
