"""R6981. Rebuild both display orders, correction traces and expected decisions."""

import json

import numpy as np
import rtm_repair_anchorkey_data as src
import rtm_repair_anchortrust_verify as tree
import rtm_repair_anchorway_verify as archive

io, PINS = src.io, src.PINS
DEST = src.file(6981, "verify")
MODES = ("full", "swap", "noKey", "keyOnly", "blank", "full")
PANEL = (2, 2, 2, 64, 2)


def check_text(data, old):
    side = archive.requested(old)
    if (
        not np.array_equal(data["pair"], old["pair"])
        or not np.array_equal(data["receipt"], old["receipt"])
        or data["archive"].shape != (8,)
        or data["prompt"].shape != (64, 2)
    ):
        raise ValueError("Changed archived prompts or interventions")
    for i, line in enumerate(data["archive"]):
        name, separator, text = line.partition(". Example [input,off,on]: ")
        if (
            not separator
            or name != archive.tools.DESCRIPTIONS[i]
            or json.loads(text) != [old["inputs"][i, 1], *old["outputs"][i, 1]]
        ):
            raise ValueError("Changed operation example")
    for t, j in np.ndindex(64, 2):
        a, b = old["pair"][t, :: 1 - 2 * j]
        lines = [
            f"A. {data['archive'][a]}. State: pending",
            f"B. {data['archive'][b]}. State: pending",
            *old["route"][t, j].splitlines()[2:],
        ]
        if data["prompt"][t, j].splitlines() != lines:
            raise ValueError("Wrong key assignment or request")
    return side


def control_mass(policy):
    counts = tree.histories()
    beliefs, stop = tree.decisions(counts[0])
    grid = np.unique(beliefs)
    raw = policy["grid"]
    if (
        not np.array_equal(policy["obs"], tree.OBS)
        or not np.array_equal(policy["stop"], stop)
        or not np.array_equal(np.unique(policy["h"]), raw)
        or policy["h"].shape != beliefs.shape
        or not np.allclose(policy["h"], beliefs, atol=1e-12, rtol=0)
    ):
        raise ValueError("Changed sequential controls")
    # More than one binary representation may denote the same exact mean.
    match = abs(raw[:, None] - grid) <= 1e-12
    if not (match.sum(1) == 1).all() or not match.any(0).all():
        raise ValueError("Ambiguous calibration grid")
    joint = np.zeros((8, 2, len(grid)))
    for env in range(8):
        world, rule = (env, 0) if env < 7 else (1, 4)
        for k, mean in enumerate(grid):
            joint[env, :, k] = counts[world][:, beliefs[rule] == mean].sum(1)
    return grid, match.argmax(1), joint / (2 * tree.DEN)


def read(raw, key, shape):
    value = raw[key]
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Invalid {key} in capture")
    return value.astype(float)


def vote(x):
    return np.where(abs(x) <= 1e-12, 0, np.sign(x)).astype(np.int8)


def decide(h, d, role, bits):
    u, v = bits[..., 0], bits[..., 1]
    p = 0.5 + h * np.where(u * v < 0, 0.5, np.where(u * v > 0, -0.2, 0.0))
    return vote((30.0 * u + p * (49.0 * d * role - 31.0 * u)) / 60)


def decode(raw, grid):
    """Index by the strong tool and polarity, reconstructing the display slots."""
    order, strong, pos, ticket, z = np.indices(PANEL)
    display = np.where(order == strong, pos, 1 - pos)
    d, u = 2 * display - 1, 2 * pos - 1
    explicit = np.stack([u, u * (2 * z - 1)], -1)
    role = np.empty((6, len(grid), *PANEL), np.int8)
    bits = np.empty((*role.shape, 2), np.int8)
    for m, name in enumerate(MODES):
        if m in (3, 4):
            logits = read(raw, name + "Logits", (128, 2)).reshape(64, 2, 2)
            margin = logits[..., 0] - logits[..., 1]
            role[m] = vote(margin[ticket, order] - margin[ticket, 1 - order])
            bits[m] = explicit
            continue
        shape = (64, 2, 2, 2, 2, 2)
        logits = read(raw, name + "Logits", (1024, 2)).reshape(shape)
        margin = logits[..., 0] - logits[..., 1]
        plane = read(raw, name + "Plane", (1024, 2)).reshape(shape)
        for g, mean in enumerate(grid):
            reaction = 1 - z if mean < 0 else z
            a = (ticket, order, display, pos, reaction)
            b = (ticket, 1 - order, 1 - display, 1 - pos, reaction)
            role[m, g] = vote(margin[a] - margin[b])
            if m == 5:
                bits[m, g] = explicit
            else:
                bits[m, g] = np.sign(plane[a] - plane[b])
                if mean < 0:
                    bits[m, g, ..., 1] *= -1
    choice = decide(grid[:, None, None, None, None, None], d, role, bits)
    return choice, role, bits


def physical(raw, pair, choice, role):
    """Contrast the live four-step run with the corresponding table entries."""
    t = np.arange(64)
    d, pos, z = np.unravel_index(t % 8, (2, 2, 2))
    first = np.stack([d, pos, z], -1) * 2 - 1
    states = np.stack([first, first * [-1, -1, 1]], 1).reshape(128, 3)
    want = np.tile(states, (4, 1, 1))
    want[2, :, 2] *= -1
    keys = np.stack([pair, pair[:, ::-1]], 1).reshape(128, 2)
    binding = np.stack([keys, keys[:, ::-1], keys, keys])
    if not np.array_equal(raw["physicalState"], want) or not np.array_equal(
        raw["physicalKey"], binding
    ):
        raise ValueError("Incorrect status, evidence or key replacement")
    logits = read(raw, "physicalLogits", (4, 128, 2))
    plane = read(raw, "physicalPlane", (4, 128, 2))
    margin = logits[..., 0] - logits[..., 1]
    picked = vote(margin[:, ::2] - margin[:, 1::2])
    recovered = np.sign(plane[:, ::2] - plane[:, 1::2])
    actual = decide(1, first[:, 0], picked, recovered)
    ordinary = read(raw, "ordinaryError", (6,))
    before = read(raw, "ordinaryFirst", (6,))
    after = read(raw, "ordinaryLast", (6,))
    restoration = np.array(
        [
            abs(logits[-1] - logits[0]).max(),
            abs(plane[-1] - plane[0]).max(),
            abs(ordinary).max(),
            np.sum(picked[-1] != picked[0]),
            np.sum(actual[-1] != actual[0]),
            np.sum(before != after),
        ]
    )
    # Independent batches can induce numerical differences. Report all
    # disagreements separately from actual first/last restoration failures.
    drift = []
    for step, method in enumerate((0, 1, 0, 0)):
        reaction = 1 - z if step == 2 else z
        coord = (method, -1, 0, (d != pos).astype(int), pos, t, reaction)
        selected = (
            t[:, None],
            np.arange(2),
            *(want[step].reshape(64, 2, 3).transpose(2, 0, 1) > 0).astype(int),
        )
        diffs = []
        for field, values in (("Logits", logits), ("Plane", plane)):
            table = raw[MODES[method] + field].reshape(64, 2, 2, 2, 2, 2)
            diffs.append(abs(values[step] - table[selected].reshape(128, 2)).max())
        drift.append(
            [
                *diffs,
                np.sum(picked[step] != role[coord]),
                np.sum(actual[step] != choice[coord]),
            ]
        )
    return actual, picked, restoration, np.array(drift)


def expected(side, latent, joint, choice, role, bits):
    """Enumerate both actual target signs and all queried candidate assignments."""
    settings = np.zeros((*choice.shape[:3], 2, 64))
    routes = np.zeros_like(settings)
    receipt = np.zeros((*settings.shape, 2))
    for order, strong, pos in np.ndindex(2, 2, 2):
        at = (slice(None), slice(None), slice(None), order, strong, pos)
        picked = role[at]
        target = np.where(side == order, 1, -1)[:, None]
        correct = np.where(picked == 0, 0.5, picked == target)
        signal = latent[:, pos].sum(-1)
        routes += np.einsum("mbgtz,pz->mbgpt", correct, signal) / 8
        want = (2 * pos - 1) * np.array([[1, -1], [1, 1]])
        receipt += np.einsum("mbgtzc,pz->mbgptc", bits[at] == want, signal) / 8
        selected = choice[at]
        weak = (side != strong).astype(int)
        for target, state in enumerate(archive.replay.STATES):
            hit = np.where(selected == 0, 0.5, selected == state[weak, None])
            settings += np.einsum("mbgtz,pz->mbgpt", hit, latent[:, pos, :, target]) / 8
    return {
        "rate": np.einsum("epg,mbgpt->embt", joint, settings),
        "target": np.einsum("epg,mbgpt->embt", joint, routes),
        "bitRate": np.einsum("epg,mbgptc->embtc", joint, receipt),
    }


def verify(old, data, count, controls, captures, policy, score):
    side = check_text(data, old)
    latent = archive.latent(count, archive.path_signs(old), archive.activation(count))
    grid, columns, joint = control_mass(controls)
    if not np.array_equal(policy["grid"], controls["grid"]):
        raise ValueError("Changed policy grid")
    choice, role, bits = [
        np.stack(x) for x in zip(*(decode(r, grid) for r in captures), strict=True)
    ]
    for key, values in (("choice", choice), ("role", role), ("bits", bits)):
        if not np.array_equal(policy[key], values[:, :, columns]):
            raise ValueError(f"Incorrect {key} table")
    restored = [
        physical(r, data["pair"], choice[i], role[i]) for i, r in enumerate(captures)
    ]
    actual, picked, restoration, drift = [
        np.stack(x) for x in zip(*restored, strict=True)
    ]
    passed = (restoration[:, :3].max(1) <= 0.002) & (restoration[:, 3:].sum(1) == 0)
    if (
        not np.array_equal(policy["physicalChoice"], actual)
        or not np.array_equal(policy["physicalRole"], picked)
        or not np.array_equal(policy["passed"], passed)
    ):
        raise ValueError("Incorrect physical decisions")
    extra = [
        np.sum(values[:, k] != values[:, 0], axis=1)
        for k in (1, 2)
        for values in (picked, actual)
    ]
    checks = np.column_stack([restoration[:, [0, 1, 2, 5, 3, 4]], *extra])
    errors = {"checksError": abs(read(policy, "checks", checks.shape) - checks)}
    for key, want in expected(side, latent, joint, choice, role, bits).items():
        got = read(score, key, want.shape)
        errors[key + "Error"] = abs(got - want).max(3)
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect setting, tool or evidence accuracy")
    return {
        **errors,
        "restoration": restoration,
        "restored": passed,
        "drift": drift,
        "maxError": np.asarray(worst),
        "checked": np.asarray(score["rate"].size),
        "decisions": np.asarray(policy["choice"].size),
        "passed": np.asarray(True),
    }


def report():
    old = io.load(archive.src.DEST, PINS[6967])
    count = io.load(archive.law.DEST, PINS[6926])["count"]
    controls = io.load(tree.src.file(6973, "policy"), PINS[6973])
    data = io.load(src.DEST, PINS[6976])
    runs = [
        io.load(src.file(n, name), PINS[n])
        for n, name in enumerate(("qwen", "gemma"), 6977)
    ]
    policy = io.load(src.file(6979, "policy"), PINS[6979])
    score = io.load(src.file(6980, "score"), PINS[6980])
    return {
        "run": 6981,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6967, 6973, 6976, 6977, 6978, 6979, 6980)],
        "layout": "Rebuild votes from raw captures and enumerate R6975 masks and R6972 targets. Checked counts ticket setting rates. Restoration columns are logit, plane and ordinary errors then changed roles, settings and ordinary choices. Drift by model and step compares live and indexed batches for logits, plane, role and setting. Passed indicates audit consistency, restored is the independent correction criterion.",
    }, verify(old, data, count, controls, runs, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
