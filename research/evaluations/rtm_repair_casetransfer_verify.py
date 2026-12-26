"""R7062. Independently replay concrete examples, transfer fits and local edits."""

import numpy as np
import rtm_repair_casetransfer_data as src
import rtm_repair_casewrite_verify as base
from rtm_repair_casetransfer_en import EN, IO_EN
from rtm_repair_casetransfer_ko import IO_KO, KO
from rtm_repair_casewrite_queries import DESCRIPTIONS
from rtm_repair_casewrite_tools import _run
from rtm_repair_casewrite_verify import lexical, read, vote

io, PINS = src.io, src.PINS
DEST = src.file(7062, "verify")


def tickets(data, old):
    """Identify the requested side from execution, preserving exact Unicode."""
    for key in (
        "history",
        "historyIndex",
        "inputs",
        "outputs",
        "signal",
        "receipt",
        "coef",
    ):
        if not np.array_equal(data[key], old[key]):
            raise ValueError("Changed prior bank or calibration")
    if data["prompt"].shape != (64, 2) or data["example"].shape != (64, 2):
        raise ValueError("Incomplete display or example")
    seen = {
        text.splitlines()[2].partition(": ")[2]
        for key in ("history", "prompt")
        for text in old[key][:, 0]
    }
    lookup = {
        text: (g, lang, v, (IO_EN, IO_KO)[lang][g][side][v])
        for lang, bank in enumerate((EN, KO))
        for g, pair in enumerate(bank)
        for side, rows in enumerate(pair)
        for v, text in enumerate(rows)
    }
    if len(lookup) != 64 or seen.intersection(lookup):
        raise ValueError("Duplicate example request")
    decoded = []
    for displays, example in zip(data["prompt"], data["example"], strict=True):
        lines = displays[0].splitlines()
        if len(lines) != 5:
            raise ValueError("Invalid request layout")
        body = lines[2].partition(": ")[2]
        entry = lookup.pop(body, None)
        if entry is None:
            raise ValueError("Unknown or repeated example")
        group, lang, variant, (x, y) = entry
        if (x, y) != tuple(example) or x in old["inputs"]:
            raise ValueError("Changed input or expected output")
        visible = [x, y]
        if group == 7 and lang == 1:
            visible = [
                "[" + " ".join(f"U+{ord(c):04X}" for c in t) + "]" for t in visible
            ]
        if not visible[0] or visible[1] not in body.partition(visible[0])[2]:
            raise ValueError("Example missing from visible request")
        hits = [j for j in range(2) if _run(group, j, x) == y]
        if len(hits) != 1:
            raise ValueError("Expected one matching operation")
        decoded.append((group, lang, hits[0], variant))
        tail = (
            ["요청: " + body, "어떤 작업을 요청했나요?", "답:"]
            if lang
            else ["Request: " + body, "Which operation was requested?", "Answer:"]
        )
        for j, display in enumerate(displays):
            a, b = DESCRIPTIONS[group][:: 1 - 2 * j]
            if display != "\n".join([f"A. {a}", f"B. {b}", *tail]):
                raise ValueError("Changed display order or content")
    index = np.asarray(decoded)
    order = np.random.default_rng(705713).permutation(64)
    if not np.array_equal(data["index"], index) or not np.array_equal(
        np.ravel_multi_index(index.T, (8, 2, 2, 2)), order
    ):
        raise ValueError("Example order or side changed")
    return index


def solve(x, labels):
    """Fit without an intercept in raw units using R7009's equivalent penalty."""
    design = x * labels[:, None]
    scale = np.linalg.norm(design, axis=0)
    if not (scale > 0).all():
        raise ValueError("Missing calibration feature")
    penalty = np.diag(scale**2 / 100)
    w = np.zeros(len(scale))
    for _ in range(50):
        p = np.exp(-np.logaddexp(0, design @ w))
        residual = design.T @ p - penalty @ w
        if np.max(abs(residual) / scale) < 1e-14 * np.sqrt(len(labels)):
            return w
        hessian = design.T @ (design * (p * (1 - p))[:, None]) + penalty
        w += np.linalg.solve(hessian, residual)
    raise ValueError("Transfer fit did not converge")


def features(margins, scores, lex, stage):
    a, b, y, s = margins[0], margins[1], margins[stage], scores[stage]
    return (
        np.column_stack([y, lex, s]),
        np.column_stack([a, lex]),
        np.column_stack([a, lex, s]),
        np.column_stack([a, lex, s, a * abs(s), s * abs(a)]),
        np.column_stack([-b, lex, s]),
    )


def decisions(train, old_index, old_lex, test, group, lex, coef):
    """Each fold buys the case signal only on a strict old-panel win."""
    old_margin = base.margin(read(train, "logits", (5, 64, 2, 2)))
    old_score = read(train, "score", (5, 64))
    learn, flipped = [features(old_margin, old_score, old_lex, k) for k in (2, 3)]
    logits = read(test, "logits", (7, 64, 2, 2))
    margins = base.margin(logits)
    scores = read(test, "score", (7, 64))
    designs = [features(margins, scores, lex, k) for k in range(2, 7)]
    choice = np.zeros((2, 9, 64), dtype=np.int8)
    primary = np.zeros((5, 64), dtype=np.int8)
    gate = np.zeros((5, 2, 8), dtype=bool)
    for g in range(8):
        keep = old_index[:, 0] != g
        select = group == g
        labels = 1 - 2 * old_index[keep, 2]
        weights = [solve(x[keep], labels) for x in learn]
        # Signed agreement counts are twice the hit totals minus the sample
        # size. Tenths keep exact ties distinct from any positive improvement.
        baseline = vote(learn[1][keep] @ weights[1]) @ labels
        for j, m in enumerate((0, 2)):
            clean, bad = [
                vote(panel[m][keep] @ weights[m]) @ labels for panel in (learn, flipped)
            ]
            for k, numerator in enumerate(base.CORRUPTION):
                weighted = (10 - numerator) * clean + numerator * bad
                gate[k, j, g] = weighted > 10 * baseline
        for i, rows in enumerate(designs):
            primary[i, select] = vote(rows[0][select] @ weights[0])
            if i >= 2:
                continue
            for m, w in enumerate(weights):
                choice[i, m, select] = vote(rows[m][select] @ w)
    for i in range(2):
        choice[i, 5:] = vote(
            np.stack(
                [
                    margins[0],
                    lex,
                    scores[i + 2],
                    coef[0] * margins[i + 2] + coef[1] * lex,
                ]
            )
        )
    return choice, gate, primary


def physical(raw, index, past, primary):
    """Compare local inversion against the inverted fourth group and clean peers."""
    for key in ("tokens", "historyTokens"):
        lengths = read(raw, key, (64, 2))
        if (
            raw[key].dtype.kind not in "iu"
            or (lengths <= 0).any()
            or (lengths[:, 0] != lengths[:, 1]).any()
        ):
            raise ValueError("Unpaired display lengths")
    delta = read(raw, "delta", (7, 64, 2))
    scores = read(raw, "score", (7, 64))
    logits = read(raw, "logits", (7, 64, 2, 2))
    subset = dict(raw, delta=delta[:5], score=scores[:5])
    _, _, errors = base.geometry(subset, index, past)
    tickets = np.arange(64)
    mixed = (index[:, 0] == 3).astype(int)
    changes = np.zeros(3)
    errors[1] = max(
        errors[1],
        abs(scores[:2] - scores[2]).max(),
        abs(scores[3] + scores[2]).max(),
    )
    restored = True
    for stage in (4, 5, 6):
        expected = mixed if stage == 5 else np.zeros(64, int)
        changes[stage - 4] = abs(logits[stage] - logits[2 + expected, tickets]).max()
        errors[1] = max(
            errors[1], abs(scores[stage] - scores[2 + expected, tickets]).max()
        )
        errors[2] = max(
            errors[2], abs(delta[stage] - delta[2 + expected, tickets]).max()
        )
        restored &= np.array_equal(primary[stage - 2], primary[expected, tickets])
    if errors[1] > 1e-10 or errors[2] > 2e-6 or (delta < 0).any():
        raise ValueError("Invalid local or restored geometry")
    passed = (
        restored
        and changes.max() <= 0.002
        and abs(read(raw, "ordinaryError", (6,))).max() <= 0.002
        and np.array_equal(
            read(raw, "ordinaryFirst", (6,)), read(raw, "ordinaryLast", (6,))
        )
    )
    return passed, errors, changes


def expected(choices, gates, index):
    """Use the integer R7041 joint and select the reader for each held-out group."""
    rate = base.expected(choices, index)["rate"]
    group = index[:, 0]
    adaptive = np.empty((5, 5, 5, 2, 2, 64))
    for t, g in enumerate(group):
        for j, reader in enumerate((0, 2)):
            adaptive[..., j, t] = np.where(
                gates[:, :, j, g], rate[..., reader, t], rate[..., 1, t]
            )
    fixed_mean = rate[1, 1].mean(axis=(0, 3))
    better = np.maximum(fixed_mean[:, [0, 2]], fixed_mean[:, 1:2])
    adaptive_mean = adaptive[1, 1].mean(axis=(0, 3))

    def gaps(keep):
        avg = rate[1, 1, 0][..., keep].mean(-1)
        return np.column_stack([avg[:, 0] - avg[:, 1], avg[:, 0] - avg[:, 1:8].max(1)])

    return {
        "rate": rate,
        "adaptive": adaptive,
        "delta": gaps(np.ones(64, dtype=bool)),
        "leave": np.stack([gaps(group != g) for g in range(8)]),
        "gateDelta": adaptive_mean - better,
    }


def verify(data, old, training, captures, policy, score):
    index = tickets(data, old)
    train_index = base.tickets(old)
    past = base.tickets(old, history=True)
    lex, old_lex = (lexical(panel["prompt"][:, 0]) for panel in (data, old))
    rows = []
    for train, raw, coef in zip(training, captures, data["coef"], strict=True):
        for key in (
            "historyState",
            "historyKey",
            "historyTokens",
            "historyLogits",
            "axis",
        ):
            if not np.array_equal(train[key], raw[key]):
                raise ValueError("Changed historical capture")
        choice, gate, primary = decisions(
            train, train_index, old_lex, raw, index[:, 0], lex, coef
        )
        rows.append((choice, gate, *physical(raw, index, past, primary)))
    choices, groups, passed, geometry, changes = [
        np.stack(col) for col in zip(*rows, strict=True)
    ]
    gates = groups.swapaxes(0, 1)
    if (
        not np.array_equal(choices, policy["choice"])
        or not np.array_equal(gates, policy["gate"])
        or not np.array_equal(passed, policy["passed"])
    ):
        raise ValueError("Incorrect transfer decisions, gate or correction")
    want = expected(choices, gates, index)
    errors = {}
    for key, value in want.items():
        diff = abs(read(score, key, value.shape) - value)
        errors[key + "Error"] = diff.max(-1) if key in ("rate", "adaptive") else diff
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect rates or comparisons")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "geometryError": geometry,
        "logitError": changes,
        "restored": passed,
        "decisions": np.asarray(choices.size),
        "gates": np.asarray(gates.size),
        "checked": np.asarray(want["rate"].size),
        "adaptiveChecked": np.asarray(want["adaptive"].size),
        "passed": np.asarray(True),
    }


def report():
    old = io.load(src.prev.DEST, PINS[7051])
    training = [
        io.load(src.prev.file(n, name), PINS[n])
        for n, name in enumerate(src.MODELS, 7052)
    ]
    data = io.load(src.DEST, PINS[7057])
    captures = [
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7058)
    ]
    policy = io.load(src.file(7060, "policy"), PINS[7060])
    score = io.load(src.file(7061, "score"), PINS[7061])
    return {
        "run": 7062,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7051, 7052, 7053, 7057, 7058, 7059, 7060, 7061)],
        "layout": "Execute both operations per example, refit without the held-out group, check reader decisions, group gates, rates and exclusions. Geometry errors cover axis, score and relative write. Logit errors cover restoration, fourth-group inversion and second restoration. Max error covers rates and comparisons.",
    }, verify(data, old, training, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
