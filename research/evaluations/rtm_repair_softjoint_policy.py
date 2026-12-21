"""R7165. Mix measured state margins with the joint posterior or its matched product."""

import numpy as np
import rtm_repair_causeuse_policy as p

io, PINS, H = p.io, p.PINS, p.H
REG = "ff131a304f2fd7d0bd07968d9967ea2c1dc0519b"
METHODS = ("hard", "product", "joint")
READERS = p.READERS


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-softjoint-{label}.json"


DEST = file(7165, "policy")


def belief_table(q, matches):
    if (
        q.shape != (4, 16)
        or not ((q >= 0) & (q <= 1)).all()
        or matches.shape != (4, 2, 2, 16)
        or not np.isin(matches, (-1, 1)).all()
    ):
        raise ValueError("Invalid visible evidence")
    out = np.empty((4, 2, 2, 2, 3, 16, 4))
    for w, v, b, t in np.ndindex(4, 2, 2, 2):
        r, s = matches[w, v, b], matches[w, 1 - v, t]
        joint = p.posterior(q[w], v, r, s, 0.5)
        keep = joint @ (H == 1)
        hard = (np.where(keep >= 0.5 - p.EPS, 1, -1)[:, None] == H).all(-1)
        product = np.where(H == 1, keep[:, None], 1 - keep[:, None]).prod(-1)
        out[w, v, b, t] = np.stack([hard, product, joint])
    return out


def scores(fixed, logits):
    if logits.shape != (2, 40, 128, 2, 2) or not np.isfinite(logits).all():
        raise ValueError("Expected both extended captures")
    m = p.panel.base.margin(logits)
    raw = fixed["readers"][:4]
    u = raw[:, -1:]
    s = fixed["signal"][:4, None]
    blank = m[:, None, 0:1]
    gain = np.asarray(p.panel.base.GAINS)[None, None, :, None]
    return np.concatenate(
        [
            m[:, 5:9, None],
            np.broadcast_to(raw, (2, 4, 12, 128)),
            np.broadcast_to(blank, (2, 4, 1, 128)),
            blank + gain * u,
            np.broadcast_to(s, (2, 4, 1, 128)),
            blank + gain * s,
            m[:, 19:23, None],
            m[:, [3, 27, 28, 29], None],
        ],
        axis=2,
    )


def decide(belief, margins, slots):
    if (
        belief.shape != (4, 2, 2, 2, 3, 16, 4)
        or not np.isfinite(belief).all()
        or (belief < -p.EPS).any()
        or not np.allclose(belief.sum(-1), 1, atol=p.EPS, rtol=0)
        or not np.allclose(
            belief[..., 1, :, :] @ H, belief[..., 2, :, :] @ H, atol=p.EPS, rtol=0
        )
        or margins.shape != (2, 4, 25, 128)
        or not np.isfinite(margins).all()
        or not np.array_equal(np.sort(slots), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Unmatched beliefs, scores or slots")
    # Translate edits relative to the observed labels into measured state rows.
    ids = ((H[:, None] * H[None, :])[:, :, None] == H).all(-1).argmax(-1)
    local = margins[:, ids, :, :]
    weighted = np.einsum("wvbtjnh,mwhrn->mwvbtjrn", belief[..., slots, :], local)
    return p.panel.base.vote(weighted).astype(np.int8)


def report():
    data = io.load(p.panel.src.DEST, PINS[7153])
    fixed = io.load(p.panel.DEST, PINS[7156])
    target = io.load(p.DEST, PINS[7162])
    logits = np.stack(
        [
            io.load(p.panel.src.file(7154 + j, name), PINS[7154 + j])["logits"]
            for j, name in enumerate(p.panel.src.MODELS)
        ]
    )
    margins = scores(fixed, logits)
    if not np.array_equal(p.panel.base.vote(margins), target["bank"]):
        raise ValueError("R7162 state readouts changed")
    belief = belief_table(target["q"], target["matches"])
    decisions = decide(belief, margins, data["index"][:, :2] @ np.array([2, 1]))
    return {
        "run": 7165,
        "registration": REG,
        "sources": [PINS[n] for n in (7153, 7154, 7155, 7156, 7162)],
        "methods": METHODS,
        "readers": READERS,
        "layout": "Four relative edits per slot under the fixed half-copy inspection model. Margins use absolute measured states. Decision by model, world, first variant, two error flags, combination rule, reader and ticket. Soft readouts may use four backbone passes per display.",
    }, {"belief": belief, "margins": margins, "decision": decisions}


if __name__ == "__main__":
    io.save(DEST, *report())
