"""R9154. Reconstruct signed actions and paired differences from the saved states."""

import numpy as np
import rtm_repair_memodaypairedloss_data as newer
import rtm_repair_memodayreflect_data as earlier
import rtm_repair_memodaysecant_data as data

eq = np.testing.assert_array_equal


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0, equal_nan=False)


def _read(state, fit, name):
    """Evaluate each language separately on the original hidden coordinates."""
    if state.shape[:2] != (64, 4) or state.ndim != 3 or not np.isfinite(state).all():
        raise ValueError("Invalid held-out states")
    out = np.empty((64, 4))
    for lang in range(2):
        loc, sd, w, bias = (
            fit[f"{name}_{key}"][lang] for key in ("loc", "sd", "w", "bias")
        )
        if np.any(sd <= 0):
            raise ValueError("Invalid readout scale")
        x = state[lang::2].astype(float)
        out[lang::2] = (((x - loc) / sd) * w).sum(axis=-1) + bias
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite projection")
    return out


def _targets(fit, seed):
    """Follow both recorded code mappings for each tenant and report label."""
    rng = np.random.default_rng(seed)
    labels = np.stack([rng.permutation(4) for _ in range(64)]) % 2 == 0
    links = np.empty((2, 64, 2), dtype=int)
    for tenant, slot in np.ndindex(2, 64):
        left = fit["left"][tenant, slot]
        right = dict(fit["right"][0, tenant, slot].tolist())
        if len(right) != 2 or set(left) != set(right) or set(right.values()) != {0, 1}:
            raise ValueError("Invalid two-hop code mapping")
        links[tenant, slot] = [right[key] for key in left]
    sign = links[..., 1] - links[..., 0]
    eq(sign[0], -sign[1])
    eq(sign[:, ::2], sign[:, 1::2])
    truth = np.stack(
        [np.take_along_axis(link, labels.astype(int), axis=1) for link in links]
    )
    eq(truth[0], 1 - truth[1])
    return sign, truth


def check(fits, raws, study, score):
    """Verify both datasets crossed with both readers and all three action rules."""
    for key in ("axis_loc", "axis_sd", "axis_w", "axis_bias"):
        eq(fits[0][key], fits[1][key])
    if (
        study["actions"].shape != (2, 2, 3, 2, 64, 4)
        or study["actions"].dtype.kind not in "biu"
        or study["sign"].shape != (2, 2, 64)
        or study["axis"].shape != (2, 64, 4)
    ):
        raise ValueError("Invalid action or axis layout")
    for key in ("positive", "negative", "mid", "delta"):
        if study[key].shape != (2, 2, 64, 4):
            raise ValueError(f"Invalid {key} layout")
    counts = {key: np.zeros((2, 2, 3), dtype=int) for key in ("hits", "both", "same")}
    diagnostics = {
        key: np.zeros((2, 2), dtype=int) for key in ("disagree", "nonpositive", "ties")
    }
    ci = np.empty((2, 2, 2))
    for i, seed in enumerate((911701, 914401)):
        raw = raws[i]
        sign, truth = _targets(fits[i], seed)
        eq(sign, raw["direction"][0])
        eq(sign, study["sign"][i])
        axis = _read(raw["x16"], fits[i], "axis")
        _close(study["axis"][i], axis)
        slot = np.arange(64)
        plus = (sign[0] < 0).astype(int)
        eq(raw["signed"][plus, slot], raw["y17"])

        # Each resample is a vector of policy multiplicities. Both languages,
        # tenants, reports and heads share the same draw within a dataset.
        rng = np.random.default_rng(915305 + i)
        draw = rng.integers(32, size=(4096, 32))
        weights = np.bincount(
            (draw + 32 * np.arange(len(draw))[:, None]).ravel(), minlength=4096 * 32
        ).reshape(4096, 32)
        for h, head in enumerate(fits):
            # Read the two measured tenant states first, then undo the
            # tenant assignment to recover the positive and negative branch.
            measured = np.stack([_read(x, head, "internal") for x in raw["signed"]])
            positive = measured[plus, slot]
            negative = measured[1 - plus, slot]
            mid = (positive + negative) / 2
            delta = (positive - negative) / 2
            for name, value in (
                ("positive", positive),
                ("negative", negative),
                ("mid", mid),
                ("delta", delta),
            ):
                _close(study[name][i, h], value)
            _close(mid + sign[..., None] * delta, measured)

            # The midpoint-free action compares the two measured scores
            # directly, without reading the stored midpoint or half-gap.
            actions = np.stack(
                (
                    measured > 0,
                    measured > measured[::-1],
                    np.where(sign[..., None] > 0, axis > 0, axis < 0),
                )
            )
            eq(study["actions"][i, h], actions)
            correct = actions == truth
            counts["hits"][i, h] = correct.sum(axis=(1, 2, 3))
            counts["both"][i, h] = correct.all(axis=1).sum(axis=(1, 2))
            counts["same"][i, h] = (actions[:, 0] == actions[:, 1]).sum(axis=(1, 2))
            diagnostics["disagree"][i, h] = np.count_nonzero(actions[1] != actions[2])
            diagnostics["nonpositive"][i, h] = np.count_nonzero(axis * delta <= 0)
            diagnostics["ties"][i, h] = np.count_nonzero(
                (axis == 0) | (delta == 0) | (measured == 0).any(axis=0)
            )
            matched = measured > 0
            same = matched[0] == matched[1]
            for k, mask in (("sameDelta", same), ("otherDelta", ~same)):
                eq(
                    score[k][i, h],
                    int(correct[0][:, mask].sum()) - int(correct[2][:, mask].sum()),
                )
            per_policy = correct.reshape(3, 2, 32, 2, 4).sum(axis=(1, 3, 4))
            differences = weights @ (per_policy[1] - per_policy[2])
            ci[i, h] = np.quantile(differences, [0.025, 0.975], method="linear")

    for key, expected in (counts | diagnostics).items():
        if score[key].dtype.kind not in "iu":
            raise ValueError(f"Expected integer counts for {key}")
        eq(score[key], expected)
    if score["exact"].shape != () or score["exact"].dtype.kind != "b":
        raise ValueError("Expected a scalar exactness flag")
    eq(score["exact"], not any(x.any() for x in diagnostics.values()))
    _close(score["ci"], ci)
    return {"reproduced": np.array(True)}


def report():
    return {
        "run": 9154,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9119, 9120, 9144, 9145, 9152, 9153)],
        "layout": (
            "Independent two-hop labels, both measured branches, strict zero "
            "thresholds, counts and paired policy intervals for all four "
            "dataset and reader combinations."
        ),
    }, check(
        (earlier.read(9119), newer.read(9144)),
        (earlier.read(9120), newer.read(9145)),
        data.read(9152),
        data.read(9153),
    )


if __name__ == "__main__":
    data.io.save(data.file(9154, "verify"), *report())
