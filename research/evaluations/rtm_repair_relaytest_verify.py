"""R6953. Validate library traces, evidence reads and all predicted actions."""

import numpy as np
import rtm_repair_canary_verify as replay
import rtm_repair_echo_law as law
import rtm_repair_relaytest_data as src
import rtm_repair_relaytest_tools as tools

io, PINS = src.io, src.PINS
DEST = src.file(6953, "verify")
CONTROLS = (1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12)


def requested(data):
    """Recover the target from the words and displayed operation descriptions."""
    from rtm_repair_relaytest_en import EN
    from rtm_repair_relaytest_ko import KO

    lookup = {
        prefix + text: (tool, version)
        for prefix, queries in (("Request: ", EN), ("요청: ", KO))
        for tool, rows in enumerate(queries)
        for version, text in enumerate(rows)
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
        raise ValueError("Incomplete or ambiguous candidate panel")
    side = []
    versions = []
    for ticket, ids in enumerate(pair):
        displays = [s.splitlines() for s in data["prompt"][ticket]]
        if len(displays[0]) < 3 or displays[0][2:] != displays[1][2:]:
            raise ValueError("Question changed across displays")
        question = displays[0][2]
        key = lookup.pop(question, None)
        if key is None or key[0] not in ids:
            raise ValueError("Unknown, repeated or missing operation")
        for order, header in enumerate(displays):
            a, b = tools.DESCRIPTIONS[ids[order]], tools.DESCRIPTIONS[ids[1 - order]]
            if header[:2] != [
                f"Option: {name}. State: pending" for name in (a, b)
            ] or data["route"][ticket, order].splitlines()[:3] != [
                f"A. {a}",
                f"B. {b}",
                question,
            ]:
                raise ValueError("Incorrect displayed candidate order")
        side.append(int(ids[1] == key[0]))
        versions.append(key[1])
    return np.asarray(side), np.asarray(versions)


def check_library(data):
    records, outputs = tools.library()
    if not np.array_equal(records, data["inputs"]) or not np.array_equal(
        outputs, data["outputs"]
    ):
        raise ValueError("Recorded library inputs or responses changed")
    replay.check_trace(data)
    observed = data["trace"][..., 2]
    initial = data["trace"][..., 0]
    if not np.array_equal(np.where(observed == initial, 1, -1), data["receipt"]):
        raise ValueError("Mismatched intervention signs")


def expected(count, choice, side):
    if (
        choice.shape != replay.PANEL
        or not np.isin(choice, [-1, 0, 1]).all()
        or side.shape != (64,)
        or side.dtype.kind not in "iu"
        or not np.isin(side, [0, 1]).all()
    ):
        raise ValueError("Invalid decisions or requested sides")
    mass = replay.episodes(count)
    # Every row, including method 12, is an actual blind prediction.
    rate = np.zeros(replay.PANEL)
    for strong, u in np.ndindex(2, 2):
        requested_role = (side != strong).astype(int)
        actions = choice[:, :, :, strong, u]
        for target, values in enumerate(replay.STATES):
            truth = values[requested_role, None]
            correct = np.where(actions == 0, 0.5, actions == truth)
            rate[:, :, :, strong, u] += correct @ mass[:, u, :, target].T
    return rate


def accuracy(sign):
    if sign.shape != (2, 13, 1024, 2) or not np.isin(sign, [-1, 0, 1]).all():
        raise ValueError("Missing sign reads")
    # Within each ticket/order/d the four (u,z) pairs are --,-+,+-,++.
    truth = np.tile([[-1, 1], [-1, -1], [1, -1], [1, 1]], (256, 1))
    return np.where(sign == 0, 0.5, sign == truth).mean(2)


def verify(data, count, policy, score):
    side, version = requested(data)
    for key, recovered in (("side", side), ("version", version)):
        if key in score and not np.array_equal(score[key], recovered):
            raise ValueError("Mismatch in requested tool or wording")
    check_library(data)
    rate = expected(count, policy["choice"], side)
    bit = accuracy(policy["sign"])
    ticket = rate.mean(axis=(2, 3, 4, 6))
    mean = ticket.mean(-1)
    leave = []
    for tool in range(8):
        keep = (data["pair"] != tool).all(1)
        if not keep.any():
            raise ValueError("No requests after endpoint deletion")
        avg = ticket[:, :, keep].mean(-1)
        leave.append(avg[:, 0] - avg[:, CONTROLS].max(-1))

    def error(key, expected):
        actual = score[key]
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            raise ValueError(f"Malformed {key} panel")
        return abs(expected - actual)

    rates = error("rate", rate)
    averages = error("mean", mean)
    bits = error("bit", bit)
    deletions = error("leave", np.stack(leave))
    worst = max(x.max() for x in (rates, averages, bits, deletions))
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Relay evidence or latent rate mismatch")
    return {
        "rateError": rates.max((2, 3, 4, 5, 6)),
        "meanError": averages,
        "bitError": bits,
        "leaveError": deletions,
        "maxError": np.asarray(worst),
        "checked": np.asarray(rate.size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(src.DEST, PINS[6948])
    count = io.load(law.DEST, PINS[6926])["count"]
    policy = io.load(src.file(6951, "policy"), PINS[6951])
    score = io.load(src.file(6952, "score"), PINS[6952])
    return {
        "run": 6953,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6948, 6951, 6952)],
        "layout": "Recover the requested tool, rerun library calls and check intervention traces. Enumerate latent targets for all 13 predictions. Verify both bits and eight endpoint deletions. Checked counts individual rates.",
    }, verify(data, count, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
