"""R7035. Replay the shorter displays at fixed direction and pilot probabilities."""

import json

import numpy as np
import rtm_repair_channelpilot_verify as old
import rtm_repair_langpair_verify as language
import rtm_repair_plainbind_data as src

audit, glass, prior = old.audit, old.glass, old.prior
io, PINS = src.io, src.PINS
DEST = src.file(7035, "verify")


def unchanged(original, data):
    """Move each short selector slope to its new input coordinate."""
    if not np.array_equal(data["prompt"], original["route"]):
        raise ValueError("Display differs from the unmarked selector")
    for key in original.keys() - {"prompt", "coef"}:
        if not np.array_equal(data[key], original[key]):
            raise ValueError(f"Changed {key}")
    trained = audit.read(original, "coef", (2, 7, 4))
    want = trained.copy()
    for column, paired, single in ((0, 0, 1), (1, 2, 4)):
        want[:, [paired, single]] = 0
        want[:, paired, column] = trained[:, 3, 2]
        want[:, paired, 3] = trained[:, 3, 3]
        want[:, single, column] = trained[:, 5, 2]
    if not np.array_equal(want, data["coef"]):
        raise ValueError("Changed short selector coefficients")


def geometry(raw, meta, baseline, scale):
    """The same 128 token lengths cover one blank, eight writes and three replays."""
    language.geometry(raw, baseline, scale)
    lengths = raw["routeTokens"]
    if (
        lengths.shape != (128,)
        or lengths.dtype.kind not in "iu"
        or (lengths <= 0).any()
        or not np.array_equal(lengths, raw["promptTokens"])
        or not np.array_equal(lengths, baseline["routeTokens"])
    ):
        raise ValueError("Unequal length displays")
    for name, copies in (("shared", 8), ("physical", 3), ("route", 1), ("blank", 1)):
        if (
            meta["forwardRows"][name] != 128 * copies
            or meta["forwardTokens"][name] != int(lengths.sum()) * copies
        ):
            raise ValueError("Unequal capture budget")
    if meta["forwardRows"]["ordinary"] != 12:
        raise ValueError("Missing ordinary checks")


def frozen(direction, previous):
    """Reconstruct live and switched pilot frequencies from exact probe counts."""
    want, metrics, prob = old.reference()
    grid = audit.read(direction, "grid", want["grid"].shape)
    weights = np.zeros((2, 6, 12))
    for live in range(2):
        weights[live, :2, 1] = 1
        weights[live, 2, 3:] = prob[live]
        weights[live, 3, 3:] = prob[1 - live]
        weights[live, 4, 2 * (1 - live)] = 1
        weights[live, 5, 0] = 1
    errors = {"gridError": abs(grid - want["grid"])}
    for key, expected in (("joint", metrics["joint"]), ("weights", weights)):
        errors[key + "Error"] = abs(
            audit.read(previous, key, expected.shape) - expected
        )
    if max(x.max() for x in errors.values()) > 1e-12:
        raise ValueError("Changed direction or mixed pilot law")
    return grid, metrics, prob, errors


def verify(original, data, count, captures, direction, previous, policy, score):
    unchanged(original, data)
    grid, metrics, prob, errors = frozen(direction, previous)
    if not np.array_equal(policy["grid"], grid) or not np.array_equal(
        policy["coef"], data["coef"]
    ):
        raise ValueError("Changed direction or calibration")
    weights = audit.read(data, "weights", (2, 2, 2))
    results = []
    for raw, w, coef in zip(captures, weights, data["coef"], strict=True):
        current = {**raw, "transfer": w}
        decisions = audit.decode(current, data["route"], grid, coef)
        results.append((*decisions, *audit.physical(current, data["route"], coef)))
    choice, role, actual, picked, checks = [
        np.stack(x) for x in zip(*results, strict=True)
    ]
    restored = (checks[:, :3] <= 0.002).all(1) & (checks[:, 3:6] == 0).all(1)
    for key, expected in (
        ("choice", choice),
        ("physicalChoice", actual),
        ("physicalRole", picked),
        ("passed", restored),
    ):
        if not np.array_equal(policy[key], expected):
            raise ValueError(f"Changed {key}")
    errors["checksError"] = abs(audit.read(policy, "checks", checks.shape) - checks)
    errors["roleError"] = (
        abs(audit.read(policy, "role", role.shape) - role).reshape(2, 21, -1).max(-1)
    )
    # The original marked and unmarked selectors independently identify each
    # target. The new displays must match the latter byte for byte.
    side = glass.requested(original, prior.EN, prior.KO, prior.tools)
    signs = glass.path_signs(data, prior.tools)
    latent = glass.archive.latent(count, signs, glass.archive.activation(count))
    metrics["rate"] = glass.live.expected(choice, latent, side, metrics["joint"])
    metrics.update(old.mixture(metrics, prob))
    for key in ("rate", "mixRate"):
        expected = metrics[key]
        errors[key + "Error"] = abs(
            audit.read(score, key, expected.shape) - expected
        ).max(-1)
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Inconsistent replay or setting forecast")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "checked": np.asarray(metrics["rate"].size),
        "decisions": np.asarray(choice.size),
        "restored": restored,
        "passed": np.asarray(True),
    }


def report():
    original = io.load(prior.src.DEST, PINS[7012])
    data = io.load(src.DEST, PINS[7030])
    direction = io.load(old.src.DEST, PINS[7027])
    previous = io.load(old.src.file(7028, "score"), PINS[7028])
    count = io.load(glass.archive.law.DEST, PINS[6926])["count"]
    captures = []
    for j, name in enumerate(("qwen", "gemma")):
        path = src.file(7031 + j, name)
        baseline_path = prior.src.file(7013 + j, name)
        raw = io.load(path, PINS[7031 + j])
        baseline = io.load(baseline_path, PINS[7013 + j])
        meta = json.loads(path.read_text())
        earlier = json.loads(baseline_path.read_text())
        if meta["physicalMode"] != "shared" or any(
            meta[k] != earlier[k]
            for k in ("name", "block", "read", "revision", "ids", "axisSeed")
        ):
            raise ValueError("Changed measurement layer or intervention")
        geometry(raw, meta, baseline, glass.status.SCALE[j])
        captures.append(raw)
    policy = io.load(src.file(7033, "policy"), PINS[7033])
    score = io.load(src.file(7034, "score"), PINS[7034])
    return {
        "run": 7035,
        "registration": src.REG,
        "sources": [
            PINS[n]
            for n in (6926, 7012, 7013, 7014, 7027, 7028, 7030, 7031, 7032, 7033, 7034)
        ],
        "layout": "Reconstruct unmarked inputs, selector slopes and token budgets. Verify all reader decisions, live correction and ticket rates under the independently reconstructed R7029 mixtures.",
    }, verify(original, data, count, captures, direction, previous, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
