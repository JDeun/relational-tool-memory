"""R5807. Capture actual library exceptions without exposing a stage or mode label."""

import base64
import binascii
import configparser
import csv
import json
import re

import numpy as np
import tomllib

NAMES = ("json", "ini", "base64", "utf8", "toml", "csv", "hex", "ascii")
MARKERS = ("poppy", "juniperleaf")
ERRORS = (ValueError, configparser.Error, csv.Error, binascii.Error)


def first(name, strict, marker):
    if not marker.isalpha() or not marker.isascii():
        raise ValueError("Expected a local ASCII fixture")
    if name == "json":
        return json.loads('"' + marker + '\x01tail"', strict=strict)
    if name == "ini":
        return configparser.ConfigParser(strict=strict).read_string(
            "[sample]\nitem=" + marker + "\nitem=tail\n"
        )
    if name == "base64":
        return base64.b64decode(
            b"!" + base64.b64encode(marker.encode()), validate=strict
        )
    if name in ("utf8", "ascii"):
        return (marker.encode() + b"\xff").decode(
            name, errors="strict" if strict else "replace"
        )
    if name == "toml":
        control = "\x01" if strict else "\\u0001"
        return tomllib.loads('tag="' + marker + control + 'tail"')
    if name == "csv":
        return next(csv.reader(['"' + marker + '"x,tail'], strict=strict))
    if name == "hex":
        data = marker.encode().hex() + " "
        return binascii.unhexlify(data) if strict else bytes.fromhex(data)
    raise KeyError(name)


def second(name, marker):
    if name == "json":
        return json.loads('{"item":}')
    if name == "ini":
        return configparser.ConfigParser().read_string("item=" + marker)
    if name == "base64":
        return base64.b64decode(b"YX")
    if name == "utf8":
        return int(marker)
    if name == "toml":
        return tomllib.loads("items=[1")
    if name == "csv":
        return next(csv.reader([marker], delimiter="::"))
    if name == "hex":
        return bytes.fromhex("GG")
    if name == "ascii":
        return float(marker)
    raise KeyError(name)


def preliminary(name, message):
    # Strip values and locations. Do not translate exception text to a class.
    if name in ("utf8", "ascii"):
        message = re.sub(r"^'.*?' codec can't decode .*?: ", "", message)
        message = re.sub(r": '[a-z]+'$", "", message)
    if name == "ini":
        message = message.splitlines()[0]
        message = re.sub(r"^While reading from .*?: ", "", message)
        message = message.replace("'item' ", "").replace("'sample' ", "")
    if name == "json":
        message = re.sub(r"(?: at)?: line .*$", "", message)
    if name == "toml":
        message = re.sub(r" \(at (?:line .*|end of document)\)$", "", message)
        message = re.sub(r" '\\\\x[0-9a-fA-F]+'", "", message)
    if name == "hex":
        message = message.replace("fromhex() arg", "argument")
        message = re.sub(r" at position [0-9]+$", "", message)
    return message.strip()


def redact(name, message):
    text = preliminary(name, message)
    text = re.sub(r" '\\x[0-9a-fA-F]+'", "", text)
    text = re.sub(r"(?i)\b(?:base64|hexadecimal)\b", "[format]", text)
    return text


def collect():
    rows = []
    for name in NAMES:
        for marker in MARKERS:
            for enabled in (False, True):
                try:
                    first(name, enabled, marker)
                except ERRORS as e:
                    stage, exc = 1, e
                else:
                    try:
                        second(name, marker)
                    except (*ERRORS, TypeError) as e:
                        stage, exc = 2, e
                    else:
                        raise ArithmeticError("Expected a second-stage failure")
                message = redact(name, str(exc))
                rows.append(
                    (
                        name,
                        marker,
                        enabled,
                        stage,
                        type(exc).__name__,
                        str(exc),
                        message,
                    )
                )
    return rows


def validate(rows):
    messages = np.array([x[-1] for x in rows]).reshape(len(NAMES), 2, 2)
    if (messages == "").any():
        raise ValueError("Empty message")
    for name, marker, enabled, stage, _, _, msg in rows:
        if stage != 2 - int(enabled) or marker in msg or name in msg.lower():
            raise ValueError((name, stage, msg))
    np.testing.assert_array_equal(messages[:, 0], messages[:, 1])
    observed = messages[:, 0]
    if (observed[:, 0] == observed[:, 1]).any():
        raise ValueError("Same message for both settings")
    if set(observed[:4].flat) & set(observed[4:].flat):
        raise ValueError("Development message reused")
    outputs = np.empty((len(NAMES), 2, 2), np.uint8)
    for i, name in enumerate(NAMES):
        for j, marker in enumerate(("fir", "scarletoak")):
            for strict in (False, True):
                try:
                    first(name, strict, marker)
                except ERRORS:
                    outputs[i, j, int(strict)] = 1
                else:
                    outputs[i, j, int(strict)] = 0
    if not (outputs == [0, 1]).all():
        raise ValueError("Probe or target does not track setting")
    return observed, outputs
