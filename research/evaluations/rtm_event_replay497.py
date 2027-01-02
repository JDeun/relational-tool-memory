"""Offline, grouped replay of public action -> immediate -> delayed events."""

import io
import json
import re
import sys
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from rtm_event_delta497 import ZERO, dual, external, read, state

ARCHIVE = "c9f7adaa7c505bffa06ea60d9b8efc4206ce1c4bf8c71a374b21d24360a43137"
METHODS = ("off", "verb", "nearest", "sum", "damaged", "delta", "dual")


def scene(world):
    def canonical(obj):
        return {
            **{k: obj[k] for k in ("name", "type", "uuid", "properties")},
            "contains": sorted(obj["contains"]),
        }

    objects = sorted(
        [canonical(obj) for obj in world["objects"]], key=lambda v: v["uuid"]
    )
    return json.dumps(objects, sort_keys=True, separators=(",", ":"))


def words(text):
    return re.findall("[a-z]+", re.sub(r"\(ID:\s*[0-9]+\)", "", text).lower())


def features(before, command):
    tokens = words(command)
    verb = tokens[0] if tokens else "_"
    active = set(tokens)
    features = {"word:" + t for t in active}
    for obj in before["objects"]:
        if not active.intersection(words(obj["name"])):
            continue
        kind = obj["type"]
        features.update(("type:" + kind, "action:" + verb + "/" + kind))
        for k, v in obj["properties"].items():
            if type(v) is bool:
                features.add("flag:" + verb + "/" + k + "/" + str(int(v)))
    return ("verb:" + verb, *sorted(features))


def observation(row):
    before = row["current_state"]
    action = row["action_state"]
    command = action["lastAction"]
    k = features(before, command)
    prefix = scene(before)
    middle = scene(action)
    after = scene(row["tick_state"])
    y = int(prefix != middle) + 2 * int(middle != after)
    return row["game"], sha256(prefix.encode()).hexdigest(), command, k, y


def groups(path):
    data = path.read_bytes()
    assert sha256(data).hexdigest() == ARCHIVE
    by_game = defaultdict(lambda: defaultdict(list))
    with ZipFile(io.BytesIO(data)) as z:
        assert z.getinfo("test.jsonl").file_size == 24244388
        with z.open("test.jsonl") as f:
            for i, line in enumerate(f):
                game, g, cmd, k, y = observation(json.loads(line))
                by_game[game][g].append((cmd, i, k, y))
    return by_game


def controls(k, history):
    verb = [0] * 4
    nearest = [0] * 4
    added = list(ZERO)
    best = -1
    query = set(k)
    for past, c in history:
        hits = len(query.intersection(past))
        verb[c] += int(past[0] == k[0])
        # Squared cosine. Use the newest example for an exact tie.
        score = Fraction(hits * hits, len(past))
        if score >= best:
            best = score
            nearest = [int(i == c) for i in range(4)]
        added[c] += Fraction(hits, 2 * len(past))
    return verb, nearest, added


def decision(scores):
    return max(range(4), key=scores.__getitem__), scores[1] - scores[2]


def fingerprint(W):
    return sha256(repr(sorted(W.items())).encode()).hexdigest()


def read_states(history, pivot):
    # Correct, withdraw, and reapply the correction to one recorded write.
    log = list(history)
    if log:
        k, y = log[pivot]
        log[pivot] = k, y ^ 1
    broken = state(log)
    if log:
        log[pivot] = k, y
    corrected = state(log)
    assert corrected == state(history)
    if log:
        log[pivot] = k, y ^ 1
    undone = state(log)
    assert undone == broken
    if log:
        log[pivot] = k, y
    applied = state(log)
    assert applied == corrected
    return broken, corrected, undone, applied


def replay(scenes):
    history = []
    pivot = None
    for digest, rows in scenes.items():
        # No writes or feedback until every action from the same state is scored.
        ordered = sorted(rows, key=lambda r: (r[0], r[1]))
        broken, W, undone, reapplied = read_states(history, pivot)
        terms = dual(history)
        decisions = {m: [] for m in METHODS}
        for _, _, k, _ in ordered:
            actual = read(k, W)
            stale = read(k, broken)
            ext = external(k, terms)
            assert actual == ext == read(k, reapplied) and stale == read(k, undone)
            scores = [ZERO, *controls(k, history), stale, actual, ext]
            for name, score in zip(METHODS, scores, strict=True):
                decisions[name].append(decision(score))

        def pack(values):
            return {
                "class": [item[0] for item in values],
                "rank": [str(item[1]) for item in values],
                "pick": max(range(len(values)), key=lambda j: values[j][1]),
            }

        yield {
            "scene": digest,
            "source": [item[1] for item in ordered],
            "seen": len(history),
            "pivot": pivot,
            "clean": fingerprint(W),
            "damaged": fingerprint(broken),
            "methods": {m: pack(v) for m, v in decisions.items()},
        }
        pivot = len(history)
        history.extend((k, c) for _, _, k, c in ordered)


if __name__ == "__main__":
    games = groups(Path(sys.argv[1]))
    print(
        json.dumps(
            {
                "source": ARCHIVE,
                "games": {name: list(replay(scenes)) for name, scenes in games.items()},
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
