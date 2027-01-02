"""Score only the sealed, independently reproduced turn journals."""

import argparse
import hashlib
import json
import lzma
from collections import Counter
from pathlib import Path

from turn_candidates import slate
from turn_data import dataset, stamp, transition
from turn_metrics import score, vocab

HERE = Path(__file__).resolve().parents[1] / "results" / "rtm-turn-490"
HASHES = {
    "06": "161d08817f456c81b550f667f99811a58c7e4eb3934b730b163555b3b64a14ef",
    "17": "bef17311c910977adb5455c4401564e02a5852dfc06ee2600d0c2435b4b5bda8",
}
METHODS = {
    "zero",
    "late",
    "reverse",
    "inside",
    "external",
    "bare",
    "recent",
    "history",
    "replay",
}


def check_predictions(d, runs):
    assert set(runs) == METHODS and runs["replay"] == runs["inside"]
    table = {s: i for i, s in enumerate(vocab(d))}
    public = []
    accumulated = {0, 1}
    visible = []
    for u in range(len(d.users)):
        row = [[table[x.value] for x in slate(d, u, f)] for f in range(len(d.fields))]
        public.append(row)
        accumulated.update(v for cs in row for v in cs)
        visible.append(set(accumulated))
    for item in runs.values():
        assert set(item) == {"event", "base", "fault", "undo", "snapshot"}
        base = item["base"]
        assert len(base) == len(d.users)
        for k in ("base", "fault", "undo", "snapshot"):
            for u, row in enumerate(item[k]):
                assert all(v in visible[u] for v, _, _ in row)
        # Reconstruct the ex ante treatment assignment without annotation.
        event = next(
            (
                [u, f, v]
                for u, row in enumerate(base[:-2])
                for f, (old, _, _) in enumerate(row)
                if old
                for v in public[u][f]
                if v != old
            ),
            None,
        )
        assert item["event"] == event
        if not event:
            assert base == item["fault"] == item["undo"] == item["snapshot"]
            continue
        u, f, alt = event
        edited = base[u].copy()
        edited[f] = [alt, "fault", "fault"]
        assert item["fault"][: u + 1] == item["undo"][: u + 1] == base[:u] + [edited]
        assert item["snapshot"][: u + 2] == base[: u + 1] + [base[u]]


def coverage(split):
    out = Counter()
    for d, y in split:
        prev = [frozenset() for _ in d.fields]
        seen = [{"dontcare"} for _ in d.fields]
        for u, truth in enumerate(y):
            for f in range(len(d.fields)):
                pool = {"dontcare"} | {x.value for x in slate(d, u, f)}
                seen[f].update(pool)
                if truth is not None and truth[f]:
                    t = transition(prev[f], truth[f])
                    out[t + "_local"] += bool(pool & truth[f])
                    out[t + "_prefix"] += bool(seen[f] & truth[f])
            if truth is not None:
                prev = truth
    return dict(out)


def verify(root):
    data, report = dataset(root)
    assert report == json.loads((HERE / "sampling.json").read_bytes())
    out = {"coverage": {s: coverage(data[s]) for s in ("dev", "test")}}
    for tag, digest in HASHES.items():
        packed = (HERE / (tag + ".json.xz")).read_bytes()
        assert hashlib.sha256(packed).hexdigest() == digest
        trial = json.loads(lzma.decompress(packed))
        assert trial["tag"] == tag and trial["sample"] == stamp(report)
        out[tag] = {"model": trial["model"], "bindings": trial["bindings"]}
        for split in ("dev", "test"):
            rows = trial["results"][split]
            for (d, _), runs in zip(data[split], rows, strict=True):
                check_predictions(d, runs)
            metrics = score(data[split], rows)
            for r in metrics.values():
                counts = report["parts"][split]["counts"]
                assert all(
                    r[k] == counts[k]
                    for k in (
                        "active_frames",
                        "active",
                        "frames",
                        "turns",
                        "calls",
                        "add",
                        "replace",
                        "keep",
                        "empty",
                    )
                )
                assert r["correct"] + r["missed"] + r["wrong"] == r["active"]
                assert r["false_positive"] + r["empty_correct"] == r["empty"]
                assert (
                    r["joint"] - metrics["inside"]["joint"]
                    == r["joint_won"] - r["joint_lost"]
                )
                assert (
                    r["correct"] - metrics["inside"]["correct"]
                    == r["active_won"] - r["active_lost"]
                )
                assert (
                    r["fault_correct"]
                    == r["post_correct"] - r["fault_lost"] + r["fault_gained"]
                )
            out[tag][split] = metrics
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    print(json.dumps(verify(parser.parse_args().root), sort_keys=True))
