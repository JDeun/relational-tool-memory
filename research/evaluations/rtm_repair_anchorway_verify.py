"""R6972. Replay known-cause anchors and enumerate the conflict target law."""

from fractions import Fraction
from itertools import product

import numpy as np
import rtm_repair_anchorway_data as src
import rtm_repair_anchorway_tools as tools
import rtm_repair_canary_verify as replay
import rtm_repair_echo_law as law

io, PINS = src.io, src.PINS
DEST = src.file(6972, "verify")
PANEL = (2, 13, 3, 2, 2, 2, 64, 2)
BUDGETS = (0, 1, 4)


def requested(data):
    """Identify the requested operation from text and both candidate headers."""
    from rtm_repair_anchorway_en import EN
    from rtm_repair_anchorway_ko import KO

    lookup = {
        prefix + text: tool
        for prefix, queries in (("Request: ", EN), ("요청: ", KO))
        for tool, rows in enumerate(queries)
        for text in rows
    }
    pair = data["pair"]
    if (
        len(lookup) != 64
        or data["prompt"].shape != (64, 2)
        or pair.shape != (64, 2)
        or data["route"].shape != (64, 2)
        or pair.dtype.kind not in "iu"
        or not np.isin(pair, np.arange(8)).all()
        or np.any(pair[:, 0] == pair[:, 1])
    ):
        raise ValueError("Incomplete or ambiguous candidates")
    side = []
    for ticket, ids in enumerate(pair):
        direct, reverse = (s.splitlines() for s in data["prompt"][ticket])
        if len(direct) < 3 or direct[2:] != reverse[2:]:
            raise ValueError("Question changed across displays")
        target = lookup.pop(direct[2], None)
        if target is None or target not in ids:
            raise ValueError("Unknown, repeated or missing operation")
        for order, row in enumerate((direct, reverse)):
            a, b = tools.DESCRIPTIONS[ids[order]], tools.DESCRIPTIONS[ids[1 - order]]
            if row[:2] != [
                f"Option: {name}. State: pending" for name in (a, b)
            ] or data["route"][ticket, order].splitlines()[:3] != [
                f"A. {a}",
                f"B. {b}",
                row[2],
            ]:
                raise ValueError("Incorrect candidate order")
        side.append(int(ids[1] == target))
    return np.asarray(side)


def path_signs(data):
    records, outputs = tools.library()
    if not np.array_equal(records, data["inputs"]) or not np.array_equal(
        outputs, data["outputs"]
    ):
        raise ValueError("Recorded operation inputs or outputs changed")
    trace = data["pathTrace"]
    if trace.shape != (8, 2, 2, 2, 4) or (outputs[..., 0] == outputs[..., 1]).any():
        raise ValueError("Incomplete or non-identifying path traces")
    for tool, path, cause, active in np.ndindex(8, 2, 2, 2):
        changed = active and path != cause
        want = outputs[tool, 0, [1, 1, int(not changed), 1]]
        if not np.array_equal(trace[tool, path, cause, active], want):
            raise ValueError("Unexpected agreement or restoration trace")
    signs = np.where(trace[..., 0] == trace[..., 2], 1, -1)
    if not np.array_equal(signs, data["pathSign"]) or not (signs == signs[:1]).all():
        raise ValueError("Trace does not match path signs")
    return signs[0]


def activation(count):
    if count.shape != (2, 4, 4, 2) or count.dtype.kind not in "iu" or (count < 0).any():
        raise ValueError("Invalid latent count table")
    archive = count[1, :, 3, :]
    total = int(archive.sum())
    if not total or int(archive[:, 1].sum()) * 7 != total * 4:
        raise ValueError("Wrong historical activation probability")
    return Fraction(int(archive[:, 1].sum()), total)


def anchor_mass(signs, p):
    """Enumerate active flags of every L and E record, including silent anchors."""
    mass = np.full((3, 2, 3), Fraction(0), object)
    for k, n in enumerate(BUDGETS):
        for events in product((0, 1), repeat=2 * n):
            weight = p ** sum(events) * (1 - p) ** (len(events) - sum(events))
            for path in (0, 1):
                changed = {
                    j % 2 for j, v in enumerate(events) if signs[path, j % 2, v] < 0
                }
                if len(changed) > 1:
                    raise ValueError("Both known causes reacted to the same path")
                h = 0 if not changed else (1 if 1 in changed else -1)
                mass[k, path, h + 1] += weight
    if not (mass.sum(-1) == 1).all():
        raise ValueError("Lost anchor probability")
    return mass.astype(float)


def latent(count, signs, p):
    """Use actual strong sign orientations in latent (A, B) order."""
    mass = np.full((2, 2, 2, 4), Fraction(0), object)
    for path, cause, u in np.ndindex(2, 2, 2):
        # For negative u the conflict is (-,+), otherwise (+,-).
        current = count[cause, :, 1 + u, :]
        total = int(current.sum())
        if not total:
            raise ValueError("Impossible observation")
        for target, copy, active in np.ndindex(4, 2, 2):
            z = int(signs[path, cause, active] > 0)
            mass[path, u, z, target] += Fraction(
                int(current[target, copy]), 2 * total
            ) * (p if active else 1 - p)
    if (
        not (mass.sum((2, 3)) == 1).all()
        or not (mass[0].sum(-1) == mass[1].sum(-1)).all()
    ):
        raise ValueError("Unexpected path signal law")
    return mass.astype(float)


def expected(count, signs, choice, side):
    if (
        choice.shape != PANEL
        or not np.isin(choice, [-1, 0, 1]).all()
        or side.shape != (64,)
        or not np.isin(side, [0, 1]).all()
    ):
        raise ValueError("Invalid forecasts or requested side")
    p = activation(count)
    anchors = anchor_mass(signs, p)
    mass = latent(count, signs, p)
    # First condition on path and h, averaging both display orders,
    # strong assignments and observed strong polarities equiprobably.
    scores = np.zeros((2, 13, 3, 2, 64))
    for order, strong, u in np.ndindex(2, 2, 2):
        actions = choice[:, :, :, order, strong, u]
        role = (side != strong).astype(int)
        for target, actual in enumerate(replay.STATES):
            correct = np.where(actions == 0, 0.5, actions == actual[role, None])
            scores += np.einsum("mrhtz,pz->mrhpt", correct, mass[:, u, :, target]) / 8
    return np.einsum("mrhpt,kph->mrkpt", scores, anchors)


def verify(data, count, policy, score):
    side = requested(data)
    if not np.array_equal(side, score["side"]):
        raise ValueError("Mismatched target side")
    signs = path_signs(data)
    rate = expected(count, signs, policy["choice"], side)
    mean = rate.mean((3, 4))
    leave = []
    for removed in range(8):
        kept = (data["pair"] != removed).all(1)
        if not kept.any():
            raise ValueError("No requests after endpoint deletion")
        avg = rate[:, :, 2][:, :, :, kept].mean((2, 3))
        leave.append(avg[:, 0] - avg[:, 1:].max(-1))

    def error(key, values):
        saved = score[key]
        if saved.shape != values.shape or not np.isfinite(saved).all():
            raise ValueError(f"Malformed {key} panel")
        return abs(values - saved)

    rates = error("rate", rate)
    averages = error("mean", mean)
    deletions = error("leave", np.stack(leave))
    worst = max(x.max() for x in (rates, averages, deletions))
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Anchor or intervention replay mismatch")
    return {
        "rateError": rates.max(-1),
        "meanError": averages,
        "leaveError": deletions,
        "maxError": np.asarray(worst),
        "checked": np.asarray(rate.size),
        "passed": np.asarray(True),
    }


def report():
    count = io.load(law.DEST, PINS[6926])["count"]
    data = io.load(src.DEST, PINS[6967])
    policy = io.load(src.file(6970, "policy"), PINS[6970])
    score = io.load(src.file(6971, "score"), PINS[6971])
    return {
        "run": 6972,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6967, 6970, 6971)],
        "layout": "Recover requested operation, check path responses and enumerate all L/E anchor activations, actual current targets and observed strong signs. Checked counts individual ticket rates.",
    }, verify(data, count, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
