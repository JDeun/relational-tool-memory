"""R6938. Verify physical traces and score the archived and current episodes."""

from itertools import product

import numpy as np
import rtm_repair_canary_data as src
import rtm_repair_echo_law as law

io, PINS = src.io, src.PINS
DEST = src.file(6938, "verify")
STATES = np.asarray(list(product((-1, 1), repeat=2)))
PANEL = (2, 13, 2, 2, 2, 64, 2)


def requested(data):
    """Identify the requested side and wording without the pairing seed."""
    from rtm_repair_canary_en import EN
    from rtm_repair_canary_ko import KO
    from rtm_repair_canary_tools import DESCRIPTIONS

    lookup = {
        prefix + text: (tool, version)
        for prefix, queries in (("Request: ", EN), ("요청: ", KO))
        for tool, rows in enumerate(queries)
        for version, text in enumerate(rows)
    }
    prompts, pair, route = data["prompt"], data["pair"], data["route"]
    if (
        len(lookup) != 64
        or prompts.shape != (64, 2)
        or pair.shape != (64, 2)
        or route.shape != (64, 2)
        or pair.dtype.kind not in "iu"
        or not np.isin(pair, np.arange(8)).all()
        or (pair[:, 0] == pair[:, 1]).any()
    ):
        raise ValueError("Incomplete or ambiguous candidates")
    side = []
    versions = []
    for tools, displays, routes in zip(pair, prompts, route, strict=True):
        direct, reverse = (p.splitlines() for p in displays)
        if len(direct) < 3 or direct[2:] != reverse[2:]:
            raise ValueError("Mismatched requests")
        for order, row, r in zip(
            (tools, tools[::-1]), (direct, reverse), routes, strict=True
        ):
            x, y = (DESCRIPTIONS[i] for i in order)
            if row[:2] != [
                f"Option: {desc}. State: pending" for desc in (x, y)
            ] or r.splitlines()[:3] != [f"A. {x}", f"B. {y}", row[2]]:
                raise ValueError("Mismatched candidates or display order")
        key = lookup.pop(direct[2], None)
        if key is None or key[0] not in tools:
            raise ValueError("Unknown, repeated or missing requested tool")
        target, version = key
        side.append(int(target == tools[1]))
        versions.append(version)
    return np.asarray(side), np.asarray(versions)


def check_trace(data):
    outputs, trace = data["outputs"], data["trace"]
    if (
        outputs.shape != (8, 3, 2)
        or (outputs[..., 0] == outputs[..., 1]).any()
        or trace.shape != (64, 2, 2, 4)
    ):
        raise ValueError("Incomplete or non-identifying returns")
    # A is the stronger candidate. Each intervention reads only B on input 0.
    for ticket, strong, z in np.ndindex(64, 2, 2):
        b = data["pair"][ticket, 1 - strong]
        want = outputs[b, 0, [1, 1, z, 1]]
        if not np.array_equal(want, trace[ticket, strong, z]):
            raise ValueError("Mismatched intervention trace")


def episodes(count):
    """Joint masses of the observed intervention signal and actual current target."""
    if count.shape != (2, 4, 4, 2) or count.dtype.kind not in "iu" or (count < 0).any():
        raise ValueError("Invalid latent count table")
    mass = np.zeros((2, 2, 2, 4))
    for cause in (0, 1):
        old = count[cause, :, 3, :]
        # u in (-,+), so actual current pairs are (-,+) and (+,-).
        for u, observed in enumerate((1, 2)):
            now = count[cause, :, observed, :]
            total = int(old.sum()) * int(now.sum())
            if not total:
                raise ValueError("Undefined conditioning event")
            for prev, leaked, target, copy in np.ndindex(4, 2, 4, 2):
                weight = int(old[prev, leaked]) * int(now[target, copy])
                mass[cause, u, 1 - leaked, target] += weight / total
    np.testing.assert_allclose(mass.sum((2, 3)), 1.0, rtol=0, atol=1e-13)
    return mass


def expected(count, choice, side):
    if (
        choice.shape != PANEL
        or not np.isin(choice, [-1, 0, 1]).all()
        or choice[:, 12].any()
        or side.shape != (64,)
        or side.dtype.kind not in "iu"
        or not np.isin(side, [0, 1]).all()
    ):
        raise ValueError("Invalid decisions, oracle placeholder or side")
    mass = episodes(count)
    # Give the oracle the requested tool and observed signal, never the cause.
    best = np.sign(mass.sum(0) @ STATES)
    rate = np.zeros(PANEL)
    for strong, u in np.ndindex(2, 2):
        roles = (side != strong).astype(int)
        actions = choice[:, :, :, strong, u].copy()
        actions[:, 12] = best[u].T[roles]
        row = rate[:, :, :, strong, u]
        for target, actual in enumerate(STATES):
            hit = (1 + actions * actual[roles, None]) / 2
            row += hit @ mass[:, u, :, target].T
    return rate


def verify(data, count, policy, score):
    side, version = requested(data)
    if not np.array_equal(side, score["side"]) or not np.array_equal(
        version, score["version"]
    ):
        raise ValueError("Wrong requested side or wording")
    check_trace(data)
    rate = expected(count, policy["choice"], side)
    per_ticket = rate.mean((2, 3, 4, 6))
    mean = per_ticket.mean(-1)
    leave = []
    for tool in range(8):
        keep = (data["pair"] != tool).all(-1)
        if not keep.any():
            raise ValueError("No requests after tool deletion")
        avg = per_ticket[:, :, keep].mean(-1)
        leave.append(avg[:, 0] - avg[:, 1:11].max(-1))

    def error(name, values):
        saved = score[name]
        if saved.shape != values.shape or not np.isfinite(saved).all():
            raise ValueError(f"Malformed {name} panel")
        return abs(saved - values)

    rates = error("rate", rate)
    averages = error("mean", mean)
    deletions = error("leave", np.stack(leave))
    worst = max(rates.max(), averages.max(), deletions.max())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Archived intervention or target replay mismatch")
    return {
        "rateError": rates.max((2, 3, 4, 5, 6)),
        "meanError": averages,
        "leaveError": deletions,
        "maxError": np.asarray(worst),
        "checked": np.asarray(rate.size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(src.DEST, PINS[6933])
    count = io.load(law.DEST, PINS[6926])["count"]
    policy = io.load(src.file(6936, "policy"), PINS[6936])
    score = io.load(src.file(6937, "score"), PINS[6937])
    return {
        "run": 6938,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6933, 6936, 6937)],
        "layout": "Check original, duplicate, intervention and restored B outputs. Enumerate old agreement and current disagreement separately in their actual sign frames, conditional on each cause. Checked counts individual expected rates.",
    }, verify(data, count, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
