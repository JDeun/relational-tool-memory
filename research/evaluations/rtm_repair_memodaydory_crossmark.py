"""Synthetic 2x2 interventions on report prefixes and measurement edit location."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_surface import REFERENCE

REG = "cf8899aaa29ebcbc0db223f695a3e52d262bae9d"
META = {
    "registration": REG,
    "reference": REFERENCE,
    "columns": [
        "code",
        "question",
        "template",
        "prefix",
        "edit",
        "numericSignal",
        "textSignal",
        "first",
        "second",
    ],
    "precision": "integers",
    "rows": 256,
}
GROUPS = {
    "original": (0,),
    "prefix": (0, 2),
    "edit": (0, 1),
    "both": (0, 3),
    "factorial": (0, 1, 2, 3),
}
PREFIX = ("Report: ", "보고서: ")
VALUE = re.compile(r"(?<![\w.+−-])([1-9][0-9]*) (min|ms|s|cm)(?![A-Za-z0-9_/])")


def _adjust(report, prefix, edit, undo):
    if undo and prefix:
        if not report.startswith(prefix):
            raise ValueError("Missing prefix")
        report = report[len(prefix) :]
    m = VALUE.search(report)
    if report.startswith(PREFIX) or not m or re.findall(r"\d+", report) != [m[1]]:
        raise ValueError("Expected a clean single-measurement report")
    if edit:
        number = str(int(m[1]) + (-1 if undo else 1))
        if len(number) != len(m[1]) or number == "0":
            raise ValueError("Only width-preserving edits")
        report = report[: m.start(1)] + number + report[m.end(1) :]
    return ("" if undo else prefix) + report


def render(record, language, prefix, edit, *, undo=False):
    """Apply or undo changes. Preconditions on the semantic margin are external."""
    if (
        any(type(k) is not int for k in (language, prefix, edit))
        or type(undo) is not bool
        or language not in (0, 1)
        or prefix not in (0, 1, 2)
        or edit not in (0, 1, 2)
        or bool(prefix) != bool(edit)
        or len(record) != 3
        or any(not isinstance(s, str) or not s for s in record)
    ):
        raise ValueError("Invalid crossed edit")
    q, a, b = record
    return (
        q,
        *(
            _adjust(text, PREFIX[language] if pos == prefix else "", pos == edit, undo)
            for pos, text in enumerate((a, b), 1)
        ),
    )


def fixture(i, q, t):
    """Two synthetic symbols per field. Their meanings are assigned in advance."""
    language = t % 2
    c = i // 4

    def bit(k, s):
        return int(i % 2 == s) if c == k else i // 2 % 2

    def report(s):
        label = (("gray", "green"), ("회색", "초록색"))[language][bit(1, s)]
        value = (257, 343)[bit(0, s)]
        return (
            f"The {label} task takes {value} min.",
            f"{label} 작업은 {value} min 동안 진행됩니다.",
            f"The {label} pole is {value} cm long.",
            f"{label} 막대의 길이는 {value} cm입니다.",
        )[t]

    question = (
        ("Does the task take more than 5 h?", "Is the task green?"),
        ("작업 시간이 5 h를 초과하나요?", "작업의 색이 초록색인가요?"),
        ("Is the pole more than 3 m long?", "Is the pole green?"),
        ("막대의 길이가 3 m를 초과하나요?", "막대의 색이 초록색인가요?"),
    )[t][q]
    return (question, report(0), report(1)), (bit(q, 0), bit(q, 1))


def generate():
    data = []
    text = []
    for code, base in enumerate(REFERENCE):
        for q in range(2):
            for t in range(4):
                record, truth = fixture(code, q, t)
                for variant in range(4):
                    p, j = (1 + variant // 2, 1 + variant % 2) if base else (0, 0)
                    line = render(record, t % 2, p, j)
                    _, a, b = line
                    numeric = VALUE.search(a).groups() != VALUE.search(b).groups()
                    other = VALUE.sub("{}", a) != VALUE.sub("{}", b)
                    data.append([code, q, t, p, j, numeric, other, *truth])
                    text.append(line)
    return np.asarray(data, np.int64), np.asarray(text)


def capture(folder):
    rows, text = generate()
    io.save(folder / "crossmark.json", META, {"rows": rows, "text": text})


def _count(selected):
    def best(keys, labels):
        _, index = np.unique(keys, axis=0, return_inverse=True)
        pos = np.bincount(index[labels == 1], minlength=index.max() + 1)
        neg = np.bincount(index[labels == 0], minlength=index.max() + 1)
        return int(np.maximum(neg, pos).sum())

    def decision(cols):
        features = np.column_stack(
            (selected[:, cols].repeat(2, axis=0), np.tile([0, 1], len(selected)))
        )
        return best(features, selected[:, 7:].ravel())

    return [
        len(selected) * 2,
        len(selected),
        decision([1, 3, 5, 6]),
        decision([1, 4, 5, 6]),
        decision([1, 3, 4, 5, 6]),
        best(selected[:, [1, 3, 4, 5, 6]], selected[:, 7] != selected[:, 8]),
    ]


def scenarios(rows):
    i = np.arange(len(rows)) % 4
    ref = np.array(REFERENCE)[rows[:, 0]]
    flip_p = np.where(ref != 0, rows[:, 3] != ref, i // 2)
    flip_j = np.where(ref != 0, rows[:, 4] != ref, i % 2)
    variant = 2 * flip_p + flip_j
    return {key: _count(rows[np.isin(variant, modes)]) for key, modes in GROUPS.items()}


def replay(rows, text):
    from rtm_repair_memodaydory_equal_run import match
    from rtm_repair_memodaydory_toggle_model import signal

    for start in range(0, len(rows), 4):
        records = text[start : start + 4].tolist()
        assignments = rows[start : start + 4]
        observed = signal(records).numpy()
        shared = match(records).numpy()
        for line, flag, same, z in zip(
            records, observed, shared, assignments, strict=True
        ):
            i, q, t, p, j, d0, d1, *_ = z.tolist()
            if flag != bool((d0, d1)[q]) or same != bool(not q and not d0):
                raise ValueError("Changed read or equal-measurement flag")
            original, _ = fixture(i, q, t)
            if render(line, t % 2, p, j, undo=True) != original:
                raise ValueError("Irreversible text change")


def audit(folder, seal):
    from rtm_repair_memodaydory_crossmark_check import verify

    path = folder / "crossmark.json"
    raw = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    } or set(raw) != {"rows", "text"}:
        raise ValueError("Invalid panel")
    rows, text = raw["rows"], raw["text"]
    for saved, created in zip((rows, text), generate(), strict=True):
        np.testing.assert_array_equal(saved, created, strict=True)
    results = scenarios(rows)
    if verify(rows) != results:
        raise ArithmeticError("Independent marker counts disagree")
    replay(rows, text)
    return {
        "seal": seal,
        "registration": REG,
        "rows": len(rows),
        "restored": True,
        "signalsVerified": True,
        "verified": True,
        "columns": [
            "answers",
            "conflicts",
            "answerPrefix",
            "answerEdit",
            "answerBoth",
            "conflictBoth",
        ],
        "groups": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("capture", "audit"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("folder", type=Path)
        if mode == "audit":
            cmd.add_argument("seal")
    args = parser.parse_args()
    if args.mode == "capture":
        capture(args.folder)
    else:
        print(
            json.dumps(audit(args.folder, args.seal), allow_nan=False, sort_keys=True)
        )
