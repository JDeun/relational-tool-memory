"""R8545. Check grouped attention probabilities and inserted keys and values."""

import numpy as np
from rtm_repair_memodaycontext_recount import _codes
from rtm_repair_memodaydual_math import _features, _read, _rms


def _probabilities(query, key, denominator):
    # Query heads in each group share a single key. Factoring out Z/2
    # gives relative weights 2, exp(s), exp(-s) for text and two memories.
    score = np.einsum("bghd,bgd->bgh", query, key).reshape(256, -1) / denominator
    logs = np.stack((np.full_like(score, np.log(2)), score, -score), axis=-1)
    weights = np.exp(logs - logs.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def check(raw, orders, public):
    """Recover all three readout paths using only captured inputs and weights."""
    _, width = np.shape(raw["h"])
    _, heads, depth = np.shape(raw["query"])
    _, groups, _ = np.shape(raw["k0_internal_U"])
    scale = np.asarray(raw["scale"])
    if (
        min(width, heads, groups, depth) < 1
        or heads % groups
        or scale.size != 1
        or not np.isfinite(scale.item())
        or scale.item() <= 0
    ):
        raise ValueError("Invalid attention dimensions or scale")
    features = _features(raw, public, width)
    h = np.asarray(raw["h"], dtype=np.float64)
    x = h[128:] - h[:128].mean(axis=0)
    x /= _rms(x)
    query = _read(raw, "query", (256, heads, depth)).reshape(
        256, groups, heads // groups, depth
    )
    mass = _read(raw, "mass", (3, 3, 256, heads, 3))
    if ((mass < 0) | (mass > 1)).any() or np.abs(mass.sum(axis=-1) - 1).max() > 0.003:
        raise ValueError("Invalid attention distribution")
    sample = _read(raw, "sampleKV", (3, 2, 120, groups, 2, depth))
    days = _codes(orders["test"], (32, 2))
    row = np.arange(120)
    prompts, items = row * 256 // 120, row % 32
    denominator = np.sqrt(8 * depth)
    mass_error = np.empty((3, 3))
    sample_error = np.empty((3, 2))
    for seed in range(3):
        for path, name in enumerate(("internal", "external", "direct")):
            prefix = f"k{seed}_{name}_"
            w = _read(raw, prefix + "project_weight", (8, width))
            u = _read(raw, prefix + "U", (8, groups, depth))
            v = _read(raw, prefix + "V", (8, groups, depth))
            key = np.einsum("bi,igd->bgd", np.tanh(x @ w.T), u)
            expected = _probabilities(query, key, denominator)
            mass_error[seed, path] = np.abs(expected - mass[seed, path]).max()
            if path == 0:
                inserted = key[prompts] / (denominator * scale.item())
                keys = np.stack((inserted, -inserted), axis=2)
                values = v[days[items]].swapaxes(1, 2)
                sample_error[seed] = (
                    np.abs(keys - sample[seed, 0]).max(),
                    np.abs(values - sample[seed, 1]).max(),
                )
    errors = {
        "keyFeatureError": features,
        "keyMassError": mass_error,
        "keySampleError": sample_error,
    }
    for key, error in errors.items():
        if not np.isfinite(error).all() or error.max() > 0.003:
            raise ValueError(f"{key} exceeds reconstruction tolerance")
    return errors
