"""Offline option changes with one history input and one held-out input."""

import struct
from pathlib import PurePosixPath, PureWindowsPath

import numpy as np

_SUCCESS = ("Will the call succeed?", "호출에 성공할까?")
SPECS = (
    {
        "name": "numpy.frombuffer(bytes.fromhex(input), dtype)",
        "settings": ("dtype='<i2'", "dtype='<i4'"),
        "inputs": ("00 01 01 00", "ff 03 00 00 01 00"),
        "questions": (
            _SUCCESS,
            (
                "Will it succeed with a first element >= 512?",
                "호출에 성공하고 첫 원소가 512 이상일까?",
            ),
        ),
    },
    {
        "name": "int(input, base)",
        "settings": ("base=2", "base=8"),
        "inputs": ("123", "1011"),
        "questions": (
            _SUCCESS,
            (
                "Will it succeed with a result >= 100?",
                "호출에 성공하고 결과가 100 이상일까?",
            ),
        ),
    },
    {
        "name": "struct.unpack(fmt, bytes.fromhex(input))",
        "settings": ("fmt='>h'", "fmt='<i'"),
        "inputs": ("80 01", "80 01 00 ff"),
        "questions": (
            _SUCCESS,
            (
                "Will it succeed and return a negative integer in the tuple?",
                "호출에 성공하고 반환된 튜플에 음의 정수가 들어 있을까?",
            ),
        ),
    },
    {
        "name": "path.match('lib/*.py')",
        "settings": ("path=PureWindowsPath(input)", "path=PurePosixPath(input)"),
        "inputs": ("lib/io.py", "LIB/Parser.PY"),
        "questions": (
            ("Will the path match the pattern?", "경로가 패턴과 일치할까?"),
            (
                "Will the path match and have a stem of at least 6 characters?",
                "경로가 일치하고 확장자를 뺀 파일 이름이 6자 이상일까?",
            ),
        ),
    },
)


def run(index: int, sample: int, setting: int) -> tuple[str, bool, bool]:
    if index not in range(4) or sample not in (0, 1) or setting not in (0, 1):
        raise ValueError("Unknown tool, sample or setting")
    raw = SPECS[index]["inputs"][sample]
    if index == 0:
        data = bytes.fromhex(raw)
        try:
            array = np.frombuffer(data, dtype=("<i2", "<i4")[setting])
        except ValueError as exc:
            return type(exc).__name__, False, False
        return repr(array.tolist()), True, bool(array[0] >= 512)
    if index == 1:
        try:
            value = int(raw, (2, 8)[setting])
        except ValueError as exc:
            return type(exc).__name__, False, False
        return repr(value), True, value >= 100
    if index == 2:
        data = bytes.fromhex(raw)
        try:
            unpacked = struct.unpack((">h", "<i")[setting], data)
        except struct.error as exc:
            return type(exc).__name__, False, False
        return repr(unpacked), True, unpacked[0] < 0
    path = (PureWindowsPath, PurePosixPath)[setting](raw)
    match = path.match("lib/*.py")
    return repr(match), match, match and len(path.stem) >= 6
