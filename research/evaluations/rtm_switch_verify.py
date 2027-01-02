"""Exact integer reference and two-probe direct predictor for the switch trial."""

import json
import re
import sys
from pathlib import Path

STATES = ((2, "floor"), (2, "ceil"), (3, "floor"), (3, "ceil"))
PANELS = {"train": (6, "1234"), "A": (4, "56"), "B": (4, "78")}


def _require(condition, field):
    if not condition:
        raise ValueError(f"invalid switch {field}")


def _parse(inputs, donor=False):
    lengths = (2, 4) if donor else (4,)
    _require(isinstance(inputs, (tuple, list)) and len(inputs) in lengths, "inputs")
    result = []
    for k, text in enumerate(inputs):
        b = ("0", "9", "[1-8]", "[1-8]")[k]
        _require(
            isinstance(text, str) and re.fullmatch(rf"-?[1-8]\.[1-8]{b}[1-8]", text),
            "input digits",
        )
        result.append(int(text.replace(".", "")))
    _require((result[0] < 0) == (result[1] < 0), "probe signs")
    if len(result) == 4:
        _require(result[2] > 0 > result[3], "target signs")
    return result


def _round(n, state):
    """Signed thousandths, with // performing floor even for negative n."""
    precision, rule = state
    q = 10 ** (4 - precision)
    return q * (n // q if rule == "floor" else -((-n) // q))


def _text(n):
    units, frac = divmod(abs(n), 1000)
    sign = "-" if n < 0 else ""
    return f"{sign}{units}.{frac:03d}".rstrip("0").rstrip(".")


def _outputs(numbers, state):
    return [_text(_round(n, state)) for n in numbers]


def _infer(numbers, replies):
    _require(isinstance(replies, (list, tuple)) and len(replies) == 2, "replies")
    matches = [s for s in STATES if _outputs(numbers[:2], s) == list(replies)]
    _require(len(matches) == 1, "inconsistent or ambiguous probes")
    return matches[0]


def direct(inputs, replies, donor_inputs=None, donor_replies=None, axis=None):
    """Infer both properties from observed replies and optionally replace one."""
    numbers = _parse(inputs)
    state = list(_infer(numbers, replies))
    if axis is not None:
        _require(type(axis) is int and axis in (0, 1), "axis")
        donor = _infer(_parse(donor_inputs, donor=True), donor_replies)
        state[axis] = donor[axis]
    return _outputs(numbers[2:], state)


def _verify_group(group, digits, negative, seen):
    _require(isinstance(group, dict) and type(group.get("inputs")) is list, "group")
    numbers = _parse(group["inputs"])
    _require((numbers[0] < 0) == negative, "probe orientation")
    for n in numbers:
        _require(str(abs(n) // 1000) in digits, "panel")
        _require(abs(n) not in seen, "reused absolute input")
        seen.add(abs(n))

    observed = [_outputs(numbers[:2], s) for s in STATES]
    _require(len({a for a, _ in observed}) == 3, "first ambiguity")
    _require(len(set(map(tuple, observed))) == 4, "joint identification")
    _require(group.get("observed") == observed, "observed")
    answers = [_outputs(numbers[2:], s) for s in STATES]
    _require(group.get("answers") == answers, "answers")
    choices = []
    for n in numbers[2:]:
        values = {_round(n, s) for s in STATES}
        _require(len(values) == 4, "target separability")
        choices.append([_text(v) for v in sorted(values, key=abs)])
    _require(group.get("choices") == choices, "choices")
    edits = [[answers[s ^ 2], answers[s ^ 1]] for s in range(4)]
    _require(group.get("edits") == edits, "edits")


def verify(protocol):
    """Check all panels independently of the measured tool and its implementation."""
    _require(isinstance(protocol, dict), "protocol")
    seen = set()
    groups = 0
    for name, (size, digits) in PANELS.items():
        panel = protocol.get(name)
        _require(type(panel) is list and len(panel) == size, "panel size")
        for index, group in enumerate(panel):
            _verify_group(group, digits, bool(index % 2), seen)
            groups += 1
    return {
        "groups": groups,
        "inputs": len(seen),
        "states": 4 * groups,
        "edits": 8 * groups,
        "answers": 8 * groups,
    }


if __name__ == "__main__":
    counts = verify(json.loads(Path(sys.argv[1]).read_bytes()))
    print(json.dumps(counts, sort_keys=True, separators=(",", ":")))
