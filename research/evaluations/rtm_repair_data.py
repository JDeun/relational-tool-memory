"""R6079. Actual field interventions on past incidents, unlabelled current receipts."""

import configparser
import csv
import gzip
import re
import struct
import zlib
from difflib import SequenceMatcher
from xml.etree.ElementTree import ParseError

import numpy as np
import rtm_regex_alert as io
import rtm_repair_development as development
import rtm_repair_formats as formats
import rtm_repair_held as held

REG = "9db354aeaed9d37ba206fac732e71b8db09b871a"
MODELS = ("qwen", "gemma")
PAIRS = 24


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{label}.json"


DEST = file(6079, "data")


def tools():
    operations = development.pairs() + formats.pairs() + held.pairs()
    names = [op[0] for p in operations for op in p]
    if len(operations) != PAIRS or len(set(names)) != 48:
        raise ValueError("Expected distinct operations")
    for p in operations:
        for _, _, values in p:
            if len(values) != 6 or len(set(map(repr, values))) != 6:
                raise ValueError("Expected independent example inputs")
    return operations


def observe(pair, bad, example, repair=None):
    if bad not in (0, 1) or example not in range(1, 6) or repair not in (None, 0, 1):
        raise ValueError("Invalid intervention")
    for i, (_, call, values) in enumerate(pair):
        value = values[example if i == bad and repair != i else 0]
        try:
            call(value)
        except (
            AttributeError,
            EOFError,
            LookupError,
            ArithmeticError,
            TypeError,
            ValueError,
            configparser.Error,
            csv.Error,
            gzip.BadGzipFile,
            struct.error,
            re.error,
            zlib.error,
            ParseError,
        ) as exc:
            # Strip process-specific object addresses, retain actual diagnostic text.
            msg = re.sub(r" at 0x[0-9a-fA-F]{6,}", " at <address>", str(exc))
            return type(exc).__name__ + ": " + msg
    return ""


def schedule():
    rng = np.random.default_rng(607902)
    return np.stack([rng.permutation(4) for _ in range(PAIRS)])


def question(msg, names):
    return [
        f"Which Python call raised this error?\n{msg}\nA. {x}\nB. {y}\nAnswer:"
        for x, y in (names, names[::-1])
    ]


def lexical(x, y):
    return SequenceMatcher(None, x, y, autojunk=False).ratio()


def report():
    prompts = []
    messages = []
    names = []
    receipts = []
    episode = []
    for pair, order in zip(tools(), schedule(), strict=True):
        pair_names = [v[0] for v in pair]
        old = [observe(pair, j, 1) for j in (0, 1)]
        outcomes = [[observe(pair, j, 1, fix) for fix in (0, 1)] for j in (0, 1)]
        for j in (0, 1):
            if outcomes[j][j] or outcomes[j][1 - j] != old[j]:
                raise ValueError("Missing historical repair", pair_names)
        now = [observe(pair, int(code) // 2, 2 + int(code) % 2) for code in order]
        if not all(old + now):
            raise ValueError("Accepted malformed input", pair_names)
        names.append(pair_names)
        messages.append(old + now)
        receipts.append(outcomes)
        prompts.append([question(msg, pair_names) for msg in old + now])
        episode.append([lexical(msg, old[0]) - lexical(msg, old[1]) for msg in now])
    train = schedule()[:8].reshape(-1)
    return {
        "run": 6079,
        "registration": REG,
        "split": [8, 4, 12],
        "layout": "Each pair has two confirmed past errors and four shuffled current errors. Only 32 development labels. No probe or held repair results.",
    }, {
        "names": np.array(names),
        "messages": np.array(messages),
        "history": np.array(receipts),
        "prompts": np.array(prompts),
        "episode": np.array(episode),
        "train": (train < 2).astype(np.int8),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
