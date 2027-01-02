"""Reconstruct both sets of seven source scores without the inference code."""

import numpy as np
from rtm_repair_memodayrank_math import _training_signs, _unit
from rtm_repair_memodayscope_math import _contrast, _get, _weights


def _first(raw, seed, width):
    prefix = f"s{seed}_"
    shapes = {
        "internal_v": (2, width),
        "matched_v": (2, width),
        "linearF_v": (width,),
        "linearH_v": (width,),
        "mlp_gate_0_weight": (16, width),
        "mlp_gate_0_bias": (16,),
        "mlp_gate_2_weight": (1, 16),
        "mlp_gate_2_bias": (1,),
    }
    if {k[len(prefix) :] for k in raw if k.startswith(prefix)} != set(shapes):
        raise ValueError("Unexpected first-view parameter set")
    return {key: _get(raw, prefix + key, shape) for key, shape in shapes.items()}


def _direct(w, h, final):
    # Inputs are unit normalized. Undo the sqrt(width) factor for the MLP.
    x = np.sqrt(h.shape[-1]) * h[128:]
    hidden = np.tanh(x @ w["mlp_gate_0_weight"].T + w["mlp_gate_0_bias"])
    return (
        final[128:] @ w["linearF_v"],
        h[128:] @ w["linearH_v"],
        hidden @ w["mlp_gate_2_weight"][0] + w["mlp_gate_2_bias"][0],
    )


def check(raw, episodes, name, signs):
    """Report errors by view, seed, and reader. Native margins use saved logits."""
    shape = np.shape(raw["single_h"])
    if len(shape) != 2 or shape[1] < 1:
        raise ValueError("Missing first-view hidden dimension")
    if np.asarray(signs).dtype != np.int64 or not np.array_equal(
        signs, _training_signs(episodes)
    ):
        raise ValueError("Training signs disagree with the 128 training notices")
    width = shape[1]
    prefix = name + "_"
    prior = {k[len(prefix) :]: v for k, v in episodes.items() if k.startswith(prefix)}
    learned = _get(prior, "learned", (3, 2, 2, width))
    params = _get(raw, "params", (3, 5), integer=True)
    sizes = [2 * width, 2 * width, width, width, 16 * width + 33]
    if (params != sizes).any():
        raise ValueError("First-view parameter counts do not match")
    first = _get(raw, "firstLogits", (3, 256, 8))
    dual = _get(raw, "dualLogits", (3, 2, 256, 8))
    off = _get(raw, "off", (2, 256, 8))
    out = {"meanError": np.empty((2, 2))}
    directions = []
    matches = []
    for view, key in enumerate(("single", "dual")):
        scores = _get(raw, key, (3, 7, 256))
        derived = np.empty_like(scores)
        state = prior if view else raw
        ori = _get(state, "orientation", (3,), integer=True)
        if not np.isin(ori, (-1, 1)).all():
            raise ValueError("Expected three orientation signs")
        x, z = [], []
        for i, site in enumerate(("h", "final")):
            feature = site if view else "single_" + site
            values = _get(raw, feature, (384, width))
            mean = values[:128].mean(0)
            saved = _get(state, site + "Mean" if view else "mean_" + site, (width,))
            out["meanError"][view, i] = np.max(np.abs(mean - saved))
            x.append(_unit(values - mean))
            # R8572/73 rank and matched weights used uncentered differences.
            z.append(_unit(values) if view else x[-1])
        if view:
            derived[:, 0] = _contrast(dual)
            derived[:, 6] = _contrast(off)
        else:
            derived[:, 0] = first[..., 0] - first[..., 1]
            derived[:, 6] = off[0, :, 0] - off[0, :, 1]
        gates = np.empty((3, 384))
        for j in range(3):
            if view:
                w = _weights(prior, j, width)
                rank, matched = learned[j]
            else:
                w = _first(raw, j, width)
                rank, matched = w["internal_v"], w["matched_v"]
            gates[j] = np.tanh(z[0] @ rank[0])
            derived[j, 1] = (
                z[0][128:] @ matched[0] + z[1][128:] @ matched[1]
            ) / np.sqrt(2)
            derived[j, 2:5] = _direct(w, *x)
        train = gates[:, :128]
        direction = np.where(train @ signs >= 0, 1, -1)
        directions.append(direction)
        matches.append(ori == direction)
        derived[:, 5] = direction[:, None] * gates[:, 128:]
        if not view:
            saved = _get(raw, "trainGate", (3, 128))
            out["gateError"] = np.abs(train - saved).max(-1)
            out["gateChanges"] = ((train >= 0) != (saved >= 0)).sum(-1)
        out[key + "Error"] = np.abs(scores - derived).max(-1)
        out[key + "Changes"] = ((scores >= 0) != (derived >= 0)).sum(-1)
    out["orientation"] = np.stack(directions)
    out["orientationMatches"] = np.stack(matches)
    out["within"] = np.asarray(
        out["orientationMatches"].all()
        and all((a < 0.003).all() for k, a in out.items() if k.endswith("Error"))
        and not any(a.any() for k, a in out.items() if k.endswith("Changes"))
    )
    return out
