"""Reconstruct the two phases from public observations, independently of the model."""

import hashlib
import io
import json
import lzma
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

ZIP = "c9f7adaa7c505bffa06ea60d9b8efc4206ce1c4bf8c71a374b21d24360a43137"
RAW = Path("research/results/rtm-active-read-497/changes.json.xz")
METHODS = ("off", "verb", "nearest", "sum", "damaged", "delta", "dual")


def canonical(row):
    obj = []
    for node in row["objects"]:
        item = {
            "uuid": node["uuid"],
            "name": node["name"],
            "type": node["type"],
            "properties": node["properties"],
            "contains": sorted(node["contains"]),
        }
        obj.append(item)
    obj.sort(key=lambda e: e["uuid"])
    return json.dumps(obj, separators=(",", ":"), sort_keys=True)


def build(blob):
    by_game = defaultdict(lambda: defaultdict(list))
    with ZipFile(io.BytesIO(blob)) as z, z.open("test.jsonl") as f:
        for i, line in enumerate(f):
            obj = json.loads(line)
            x, b, c = [
                canonical(obj[k])
                for k in ("current_state", "action_state", "tick_state")
            ]
            y = (x != b) + 2 * (b != c)
            g = hashlib.sha256(x.encode()).hexdigest()
            by_game[obj["game"]][g].append((obj["action_state"]["lastAction"], i, y))
    return by_game


def audit(games, all_events):
    assert set(games) == set(all_events)
    rows = []
    for game, scenes in all_events.items():
        seen = 0
        pivot = None
        for record, (digest, events) in zip(games[game], scenes.items(), strict=True):
            assert (
                record["scene"] == digest
                and record["seen"] == seen
                and record["pivot"] == pivot
            )
            events.sort()
            assert record["source"] == [e[1] for e in events]
            assert (record["clean"] == record["damaged"]) == (seen == 0)
            labels = [e[2] for e in events]
            reward = [(0, 1, -1, 0)[y] for y in labels]
            diff = len(set(reward)) > 1
            methods = record["methods"]
            assert set(methods) == set(METHODS) and methods["delta"] == methods["dual"]
            for m, data in methods.items():
                ranks = list(map(Fraction, data["rank"]))
                assert len(ranks) == len(labels) == len(data["class"])
                assert ranks.index(max(ranks)) == data["pick"]
                assert all(v in range(4) for v in data["class"])
                assert m != "off" or (not any(ranks) and not any(data["class"]))
            rows.append(
                (
                    game,
                    seen,
                    labels,
                    reward,
                    diff,
                    methods,
                    len({e[0] for e in events}) < len(events),
                )
            )
            pivot = seen
            seen += len(events)
    return rows


def score(rows):
    counts = Counter()
    summary = {m: Counter() for m in METHODS}
    for _, seen, labels, reward, diff, methods, dupe in rows:
        counts.update(
            {
                "scenes": 1,
                "warm": int(seen > 0),
                "events": len(labels),
                "choice": int(diff),
                "multi": int(len(labels) > 1),
                "same_command": int(dupe),
            }
        )
        for y in labels:
            counts[f"class{y}"] += 1
        delta = methods["delta"]
        baseline = methods["damaged"]
        b, a = baseline["pick"], delta["pick"]
        counts.update(
            {
                "changed_pick": int(b != a),
                "improved_pick": int(reward[b] < reward[a]),
                "hurt_pick": int(reward[b] > reward[a]),
            }
        )
        for y, p, q in zip(labels, baseline["class"], delta["class"], strict=True):
            counts.update(
                {
                    "corrected": int(q == y and p != y),
                    "damaged": int(q != y and p == y),
                    "flipped": int(q != p),
                }
            )
        for m, tape in methods.items():
            dest = summary[m]
            for y, pred in zip(labels, tape["class"], strict=True):
                dest["exact"] += int(y == pred)
                dest[f"hit{y}"] += int(y == pred)
                dest["immediate"] += int(y % 2 == pred % 2)
                dest["delayed"] += int(y // 2 == pred // 2)
            regret = max(reward) - reward[tape["pick"]]
            dest["regret"] += regret
            dest["best"] += int(diff and regret == 0)
    counts["pass"] = all(
        summary["delta"]["exact"] > summary[m]["exact"]
        and summary["delta"]["regret"] < summary[m]["regret"]
        for m in ("damaged", "sum")
    )
    return {"counts": dict(counts), "methods": {m: dict(v) for m, v in summary.items()}}


def main(path):
    blob = path.read_bytes()
    assert hashlib.sha256(blob).hexdigest() == ZIP
    data = RAW.read_bytes()
    assert (
        hashlib.sha256(data).hexdigest()
        == "1695add43aebedd91e5c936f24d69542305880130e6125332e9c03103ba5a17d"
    )
    obj = json.loads(lzma.decompress(data))
    assert obj["source"] == ZIP
    rows = audit(obj["games"], build(blob))
    games = {g: score([r for r in rows if r[0] == g]) for g in obj["games"]}
    overall = score(rows)
    by_game = {
        m: {
            metric: sum(
                s["methods"]["delta"][metric] > s["methods"][m][metric]
                for s in games.values()
            )
            for metric in ["best", "exact"]
        }
        for m in METHODS
    }
    assert overall["methods"]["dual"] == overall["methods"]["delta"]
    return {
        "overall": overall,
        "games": games,
        "games_won": by_game,
        "warm": score([r for r in rows if r[1]]),
        "unique_commands": score([r for r in rows if not r[6]]),
        "without_one": [
            g for g in games if score([r for r in rows if r[0] != g])["counts"]["pass"]
        ],
    }


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), sort_keys=True, separators=(",", ":")))
