"""R6993. Recover prompt targets, interventions, plane coordinates and decisions."""

import numpy as np
import rtm_repair_anchorkey_verify as paired
import rtm_repair_anchorway_verify as archive
import rtm_repair_dispatch_data as status
import rtm_repair_glass_data as src
import rtm_repair_glass_tools as tools
import rtm_repair_livepair_verify as live
from rtm_repair_dispatch_policy import lexical
from rtm_repair_glass_en import EN
from rtm_repair_glass_ko import KO

io, PINS = src.io, src.PINS
DEST = src.file(6993, "verify")


def requested(data, EN=EN, KO=KO, tools=tools):
    """Identify every target by its text, independent of the pairing seed."""
    lookup = {
        tag + query: tool
        for tag, rows in (("Request: ", EN), ("요청: ", KO))
        for tool, queries in enumerate(rows)
        for query in queries
    }
    ids = data["pair"]
    if (
        len(lookup) != 64
        or ids.shape != (64, 2)
        or ids.dtype.kind not in "iu"
        or not np.isin(ids, np.arange(8)).all()
        or (ids[:, 0] == ids[:, 1]).any()
        or data["route"].shape != ids.shape
        or data["prompt"].shape != ids.shape
    ):
        raise ValueError("Missing or ambiguous candidates")
    side = []
    for t, row in enumerate(ids):
        request = data["route"][t, 0].splitlines()
        if len(request) != 5:
            raise ValueError("Missing selector")
        key = request[2]
        target = lookup.pop(key, None)
        if target is None or target not in row:
            raise ValueError("Unknown, repeated or absent operation")
        side.append(int(target == row[1]))
        question = (
            ["Which operation is requested?", "Answer:"]
            if key.startswith("Request: ")
            else ["어떤 작업을 요청했나요?", "답:"]
        )
        for order, (a, b) in enumerate((row, row[::-1])):
            header = [f"A. {tools.DESCRIPTIONS[a]}", f"B. {tools.DESCRIPTIONS[b]}"]
            marked = [x + ". State: pending" for x in header]
            for name, candidate in (("route", header), ("prompt", marked)):
                if data[name][t, order].splitlines() != [*candidate, key, *question]:
                    raise ValueError("Changed headers or request across displays")
    return np.array(side)


def path_signs(data, tools=tools):
    """Replay off/on settings under each activation and check the recorded trace."""
    inputs, outputs = tools.library()
    if not np.array_equal(data["inputs"], inputs) or not np.array_equal(
        data["outputs"], outputs
    ):
        raise ValueError("Operation outputs changed")
    archive.replay.check_trace(data)
    events = data["pathTrace"]
    if events.shape != (8, 2, 2, 2, 4):
        raise ValueError("Incomplete path trace")
    for i, path, cause, active in np.ndindex(8, 2, 2, 2):
        after = int(not (active and path != cause))
        want = outputs[i, 0, [1, 1, after, 1]]
        if not np.array_equal(events[i, path, cause, active], want):
            raise ValueError("Wrong intervention or failed restoration")
    signs = np.where(events[..., 0] == events[..., 2], 1, -1)
    receipt = np.where(data["trace"][..., 0] == data["trace"][..., 2], 1, -1)
    if not np.array_equal(signs, data["pathSign"]) or not np.array_equal(
        receipt, data["receipt"]
    ):
        raise ValueError("Wrong recorded signs")
    return signs[0]


def geometry(raw, unit, scale):
    """Use an independent QR factorization to reconstruct the four directions."""
    if unit.ndim != 2 or unit.shape[0] != 2 or unit.shape[1] < 4:
        raise ValueError("Invalid status axes")
    sample = np.random.default_rng(698807).standard_normal(unit.shape)
    q, r = np.linalg.qr(np.vstack((unit, sample)).T)
    want = q.T * np.sign(np.diag(r))[:, None]
    got = np.vstack(
        [paired.read(raw, key, unit.shape) for key in ("axes", "splitAxes")]
    )
    if abs(got - want).max() > 1e-6 or abs(got @ got.T - np.eye(4)).max() > 1e-6:
        raise ValueError("Changed status or evidence basis")
    for mode, n in (
        ("split", 1024),
        ("shared", 1024),
        ("signal", 1024),
        ("status", 256),
        ("blank", 128),
        ("physical", None),
    ):
        shape = (n,) if n else (3, 128)
        candidate = paired.read(raw, mode + "StatusChange", (*shape, 2))
        request = paired.read(raw, mode + "Change", shape)
        expected = 0 if mode in ("blank", "signal") else scale
        cue = 0 if mode in ("blank", "status") else 0.08
        if abs(candidate - expected).max() > 1e-6 or abs(request - cue).max() > 1e-6:
            raise ValueError("Mismatched write budget")


def control_mass(controls):
    """Marginalize the integer counts of R6987 by decision-time belief."""
    weights = live.worlds()
    _, _, sequence, h = live.trace(weights)
    _, grid, joint = live.aggregate(weights, sequence, h)
    if (
        not np.array_equal(controls["obs"], live.OBS)
        or not np.array_equal(controls["sequence"], sequence)
        or controls["h"].shape != h.shape
        or not np.allclose(controls["h"], h.astype(float), atol=1e-12, rtol=0)
        or not np.array_equal(
            controls["grid"], np.unique(np.r_[controls["h"].ravel(), -1, 0, 1])
        )
    ):
        raise ValueError("Changed control outcomes or posterior")
    match = abs(controls["grid"][:, None] - grid) <= 1e-12
    if not (match.sum(1) == 1).all() or not match.any(0).all():
        raise ValueError("Missing or ambiguous posterior")
    return grid, match.argmax(1), joint


def decode(raw, grid, routes):
    """Index displays by named coordinates rather than the paired flat indices."""
    order, strong, pos, ticket, z = np.indices(paired.PANEL)
    display = np.where(order == strong, pos, 1 - pos)
    d, u = 2 * display - 1, 2 * pos - 1
    explicit = np.stack([u, u * (2 * z - 1)], -1)
    margins = np.zeros((15, len(grid), *paired.PANEL))
    bits = np.broadcast_to(explicit, (*margins.shape, 2)).astype(np.int8)
    shape = (64, 2, 2, 2, 2, 2)
    for m, name in (
        (0, "split"),
        (1, "shared"),
        (2, "signal"),
        (13, "split"),
        (14, "split"),
    ):
        logits = paired.read(raw, name + "Logits", (1024, 2)).reshape(shape)
        margin = logits[..., 0] - logits[..., 1]
        plane = paired.read(raw, name + "Plane", (1024, 2)).reshape(shape)
        for g, h in enumerate(grid):
            reverse = m != 13 and h < 0
            reaction = 1 - z if (reverse != (m == 14)) else z
            current = (ticket, order, display, pos, reaction)
            other = (ticket, 1 - order, 1 - display, 1 - pos, reaction)
            margins[m, g] = margin[current] - margin[other]
            bits[m, g] = np.sign(plane[current] - plane[other])
            if reverse:
                bits[m, g, ..., 1] *= -1
    logits = paired.read(raw, "statusLogits", (256, 2)).reshape(64, 2, 2, 2)
    delta = logits[..., 0] - logits[..., 1]
    margins[3] = delta[ticket, order, display] - delta[ticket, 1 - order, 1 - display]
    for m, name in ((4, "blank"), (5, "route")):
        logits = paired.read(raw, name + "Logits", (128, 2)).reshape(64, 2, 2)
        delta = logits[..., 0] - logits[..., 1]
        margins[m] = delta[ticket, order] - delta[ticket, 1 - order]
    margins[6] = lexical(routes.ravel()).reshape(64, 2)[ticket, order]
    margins[7:12] = margins[[0, 1, 0, 4, 5]]
    bits[9] = bits[0]
    role = paired.vote(margins)
    reader = role.astype(float)
    reader[9:12] = np.tanh(margins[9:12] / 4)
    belief = np.broadcast_to(grid, (15, len(grid))).copy()
    belief[13] = 0
    choice = paired.decide(belief[..., None, None, None, None, None], d, reader, bits)
    choice[12] = u
    return choice, role, bits


def physical(raw, choice, role, *, mode="split", reader=0, weights=None):
    """Check replacement in live rows separately from batch-dependent drift."""
    t = np.arange(64)
    d, pos, z = np.unravel_index(t % 8, (2, 2, 2))
    first = np.stack([d, pos, z], -1) * 2 - 1
    states = np.stack([first, first * [-1, -1, 1]], 1).reshape(128, 3)
    want = np.stack([states, states * [1, 1, -1], states])
    if not np.array_equal(raw["physicalState"], want):
        raise ValueError("Incorrect physical intervention")
    logits = paired.read(raw, "physicalLogits", (3, 128, 2))
    planes = paired.read(raw, "physicalPlane", (3, 128, 2))
    margin = logits[..., 0] - logits[..., 1]
    picked = paired.vote(margin[:, ::2] - margin[:, 1::2])
    diff = planes[:, ::2] - planes[:, 1::2]
    signs = np.sign(diff if weights is None else (diff / 2) @ weights)
    actual = paired.decide(1, first[:, 0], picked, signs)
    ordinary = paired.read(raw, "ordinaryError", (6,))
    before = paired.read(raw, "ordinaryFirst", (6,))
    after = paired.read(raw, "ordinaryLast", (6,))
    checks = np.array(
        [
            abs(logits[-1] - logits[0]).max(),
            abs(planes[-1] - planes[0]).max(),
            abs(ordinary).max(),
            np.sum(before != after),
            np.sum(picked[-1] != picked[0]),
            np.sum(actual[-1] != actual[0]),
            np.sum(picked[1] != picked[0]),
            np.sum(actual[1] != actual[0]),
        ]
    )
    drift = []
    for step in range(3):
        reaction = 1 - z if step == 1 else z
        coord = (reader, -1, 0, (d != pos).astype(int), pos, t, reaction)
        selected = (
            t[:, None],
            np.arange(2),
            *(want[step].reshape(64, 2, 3).transpose(2, 0, 1) > 0).astype(int),
        )
        diffs = []
        for field, values in (("Logits", logits), ("Plane", planes)):
            table = raw[mode + field].reshape(64, 2, 2, 2, 2, 2)
            diffs.append(abs(values[step] - table[selected].reshape(128, 2)).max())
        drift.append(
            [
                *diffs,
                np.sum(picked[step] != role[coord]),
                np.sum(actual[step] != choice[coord]),
            ]
        )
    return actual, picked, checks, np.array(drift)


def expected(side, latent, joint, choice, role, bits):
    # R6981 sums over four actual sign pairs, both orders, both stronger
    # assignments, positive and negative u, both paths and possible z.
    panel = paired.expected(
        side, latent, joint.reshape(-1, 2, joint.shape[-1]), choice, role, bits
    )
    return {
        key: value.reshape(*joint.shape[:2], *value.shape[1:])
        for key, value in panel.items()
    }


def verify(
    data,
    count,
    controls,
    captures,
    policy,
    score,
    *,
    EN=EN,
    KO=KO,
    tools=tools,
    decode=decode,
    physical=physical,
):
    side = requested(data, EN, KO, tools)
    latent = archive.latent(count, path_signs(data, tools), archive.activation(count))
    grid, columns, joint = control_mass(controls)
    if not np.array_equal(policy["grid"], controls["grid"]):
        raise ValueError("Changed reader grid")
    choice, role, bits = [
        np.stack(x)
        for x in zip(
            *(decode(raw, grid, data["route"]) for raw in captures), strict=True
        )
    ]
    for key, values in (("choice", choice), ("role", role), ("bits", bits)):
        if not np.array_equal(policy[key], values[:, :, columns]):
            raise ValueError(f"Incorrect {key} table")
    restored = [physical(raw, choice[i], role[i]) for i, raw in enumerate(captures)]
    actual, picked, checks, drift = [np.stack(x) for x in zip(*restored, strict=True)]
    passed = (checks[:, :3].max(1) <= 0.002) & (checks[:, 3:6].sum(1) == 0)
    if (
        not np.array_equal(policy["physicalChoice"], actual)
        or not np.array_equal(policy["physicalRole"], picked)
        or not np.array_equal(policy["passed"], passed)
    ):
        raise ValueError("Incorrect live decisions")
    # The policy reports its plane difference in capture precision. Test
    # restoration in double precision above, then round only that reported field.
    reported = checks.copy()
    for j, raw in enumerate(captures):
        reported[j, 1] = raw["physicalPlane"].dtype.type(checks[j, 1])
    errors = {
        "checksError": abs(paired.read(policy, "checks", checks.shape) - reported)
    }
    for key, want in expected(side, latent, joint, choice, role, bits).items():
        got = paired.read(score, key, want.shape)
        errors[key + "Error"] = abs(got - want).max(4)
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect score, tool selection or evidence recovery")
    return {
        **errors,
        "checks": checks,
        "restored": passed,
        "drift": drift,
        "maxError": np.asarray(worst),
        "checked": np.asarray(score["rate"].size),
        "decisions": np.asarray(policy["choice"].size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(src.DEST, PINS[6988])
    count = io.load(archive.law.DEST, PINS[6926])["count"]
    controls = io.load(live.src.file(6985, "policy"), PINS[6985])
    captures = []
    for j, name in enumerate(("qwen", "gemma")):
        raw = io.load(src.file(6989 + j, name), PINS[6989 + j])
        unit = io.load(status.file(6899 + j, name), PINS[6899 + j])["unit"]
        geometry(raw, unit, status.SCALE[j])
        captures.append(raw)
    policy = io.load(src.file(6991, "policy"), PINS[6991])
    score = io.load(src.file(6992, "score"), PINS[6992])
    return {
        "run": 6993,
        "registration": src.REG,
        "sources": [
            PINS[n] for n in (6899, 6900, 6926, 6985, 6988, 6989, 6990, 6991, 6992)
        ],
        "layout": "Reconstruct target text, geometry, both candidate orders, actual correction and the latent outcomes under R6987 control counts. Checked counts setting rates by ticket. Drift is maximum logit and plane differences and role and setting disagreements per physical step. Restored indicates correction success separately from numerical audit consistency.",
    }, verify(data, count, controls, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
