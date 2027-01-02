"""R9058. Reconstruct all scalar alternatives before consulting the report labels."""

import numpy as np
import rtm_repair_memodayreroute_data as data


def choices(obs, raw, plan):
    lang = np.arange(64) % 2
    center = raw["pairs"].astype(float).mean(1) - obs["origin"][lang]
    state = raw["states"].astype(float) - obs["origin"][lang, None]

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    sim = unit(state) @ unit(center).T
    refs = raw["refs"].astype(float)
    valid = refs[:, 0] > refs[:, 1]
    if not np.isfinite(sim).all():
        raise ValueError("Bad cosine")
    slot = plan["address"][:, :, None]
    assigned = sim[np.arange(64)[:, None], np.arange(4), slot]
    initial = np.where((assigned >= 0.15) & valid[slot], slot, -1)
    retry = []
    top = []
    for k, pool in zip(data.WIDTHS, plan["pools"], strict=True):
        ids = pool[:, :k]
        if np.any(ids < 0) or np.any(ids % 2 != lang[:, None]):
            raise ValueError("Cross-language or missing candidate")
        cand = sim[np.arange(64)[:, None, None], np.arange(4)[:, None], ids[:, None, :]]
        cand = np.where(valid[ids][:, None, :], cand, -np.inf)
        best = cand.max(-1)
        item = ids[np.arange(64)[:, None], cand.argmax(-1)]
        top.append(np.where(np.isfinite(best), item, -1))
        recover = (initial < 0) & (best >= 0.15) & (best - assigned >= 0.10)
        retry.append(np.where(recover, item, initial))
    chosen = np.stack(retry, axis=1)
    np.testing.assert_array_equal(initial, raw["initial"])
    np.testing.assert_array_equal(chosen, raw["chosen"])
    return initial, chosen, np.stack(top), center


def combine(obs, raw, plan):
    initial, chosen, top, c = choices(obs, raw, plan)
    scores = raw["scores"].astype(float)
    base = scores[:, 0, None]
    np.testing.assert_array_equal(
        scores[:, 0], np.broadcast_to(raw["direct"], (3, 64, 4))
    )
    np.testing.assert_array_equal(
        scores[:, 2], np.where(initial >= 0, scores[:, 1], scores[:, 0])
    )
    mean = np.append(-0.5 * raw["refs"].astype(float).mean(-1), 0.0)
    lang = np.arange(64) % 2
    slope = obs["coef"].astype(float) / obs["scale"]
    projection = np.append(-0.5 * (c * slope[lang]).sum(-1), 0.0)
    alternatives = (
        base,
        scores[:, 3:],
        base + mean[chosen],
        base + projection[chosen],
        scores[:, 2, None],
        base + mean[initial[:, None]],
        scores[:, 1, None],
        base + mean[plan["address"][:, None, :, None]],
        base + mean[top][None],
    )
    allscores = np.stack(np.broadcast_arrays(*alternatives), axis=2)
    np.testing.assert_array_equal(allscores[0], allscores[2])
    g = raw["general"]
    if (
        g.shape != (24, 4)
        or np.any(g[:, 0])
        or np.any(g[:, 1] < 0)
        or np.any(raw["latency"] <= 0)
        or np.any(raw["checks"][:, 1] != 0)
    ):
        raise ValueError("Invalid replay or drift")
    kl = g[:, 1].mean()
    changes = np.count_nonzero(g[:, 2] != g[:, 3])
    return {
        "scores": allscores,
        "pred": (allscores > 0).astype(np.int64),
        "initial": initial,
        "chosen": chosen,
        "top": top,
        "kl": np.asarray(kl),
        "changed": np.asarray(changes),
        "preserved": np.asarray(kl <= 0.02 and changes <= 1),
    }


def report():
    return {
        "run": 9058,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(9055, 9058)],
        "arms": data.ARMS,
        "layout": "Phase by width by arm by language-specific policy by report. -1 means skip. Top only uses the best order-valid pair with no minimum similarity.",
    }, combine(data.read(9055), data.read(9057), data.read(9056))


if __name__ == "__main__":
    data.io.save(data.file(9058, "policy"), *report())
