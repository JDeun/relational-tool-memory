"""Rebuild raw history, response and category checks independently of the scoring path."""

import json
import sys
from pathlib import Path

from rtm_revive_stream import generate
from rtm_revive_tool import LEFT, PROBE, RIGHT, call


def unpack(row):
    if len(row) != 8 or any(type(x) != int or not 0 <= x < 256 for x in row):
        raise ValueError("history")
    return [
        [*divmod(a, 16), *divmod(b, 16)]
        for a, b in zip(row[::2], row[1::2], strict=True)
    ]


def label(h, y):
    if y == h[-1]:
        return "stay"
    if y in h:
        return "return"

    def planes(frame):
        return [tuple(i >> j & 1 for i in frame) for j in range(4)]

    new, prior = planes(y), planes(h[-1])
    for old in h[:-1]:
        if all(
            t == a or t == b for t, a, b in zip(new, prior, planes(old), strict=True)
        ):
            return "partial"
    return "novel"


def verify(raw, j):
    if raw["repeat"] != j:
        raise ValueError("wrong cohort")
    config, edits = generate(j, True)
    expected = edits.reshape(-1).tolist()
    assert raw["shift"] == expected
    n = 0
    for i, yid in enumerate(raw["answers"]):
        row, t = divmod(i, 16)
        hist = unpack(raw["packed"][i])
        assert hist == config[row, t : t + 4].tolist()
        assert raw["past"][i] == [16 * v[0] + v[1] for v in hist]
        actual = config[row, t + 4].tolist()
        for code, setting, text in zip(
            divmod(yid, 16), actual[:2], (LEFT, RIGHT), strict=True
        ):
            assert call(code, text) == call(setting, text)
        assert label(hist, actual) == raw["kind"][i]
        for k, values in raw["obs"].items():
            a = raw["actions"][k][i]
            assert call(values[i], PROBE) == call(actual[a], PROBE)
            n += 1
    assert set(raw["obs"]) == set(raw["pred"]) - {"blind"}
    for first, second in [("inside", "logistic"), ("logistic", "inside")]:
        key = first + "_" + second + "_action"
        for field in ["actions", "obs"]:
            assert raw[field][key] == raw[field][second]
        for i, (a, b) in enumerate(
            zip(raw["actions"][first], raw["actions"][second], strict=True)
        ):
            if a == b:
                assert raw["pred"][key][i] == raw["pred"][first][i]
    assert raw["external"]["restored"] and raw["external"]["isolated"]
    assert raw["external"]["disagreements"] == [0, 0, 0]
    records = list(raw["checks"].values())
    return {
        "observations": n,
        "states": len(expected),
        "audits": sum(z["count"] for z in records),
        "choice_diff": sum(z["actions"] for z in records),
        "decode_diff": sum(z["decoders"] for z in records),
        "max_delta": max(z["error"] for z in records),
        "external": raw["external"]["delta"],
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("two cohorts required")
    print(
        json.dumps(
            [
                verify(json.loads(Path(path).read_bytes()), i)
                for i, path in enumerate(sys.argv[1:])
            ],
            sort_keys=True,
        )
    )
