"""Load sealed score arrays and independently match each gold function by ID."""

import hashlib
import json
import lzma
import math
import random
from pathlib import Path

from rtm_bfcl_questions import parse, prompt
from rtm_bfcl_rank import rank

ROOT = Path(__file__).resolve().parents[1] / "results" / "rtm-bfcl-505"
LAYOUT = {
    "lexical": ["full", "rotated", "name", "anonymous", "noargs"],
    "q06-pair": ["full", "rotated"],
    "q06-fields": ["name", "anonymous", "noargs"],
    "q17-pair": ["full", "rotated"],
}
LEX = {"bm25", "field", "char", "vote"}
NEURAL = {"middle", "base"}
INTERVENTIONS = {"copy", "aligned", "swap", "slot"}


def gold(rows, raw):
    by_id = {}
    for line in raw.splitlines():
        obj = json.loads(line)
        k = obj["id"]
        if k in by_id:
            raise ValueError("duplicate gold id")
        (one,) = obj["ground_truth"]
        (name,) = one.keys()
        by_id[k] = name
    if set(by_id) != {r["id"] for r in rows}:
        raise ValueError("different record IDs")
    labels = []
    for row in rows:
        names = [f["name"] for f in row["function"]]
        indices = [j for j, x in enumerate(names) if x == by_id[row["id"]]]
        if len(indices) != 1:
            raise ValueError("gold name is missing or ambiguous")
        labels.append(indices[0])
    return labels


def lexical_check(row, entry):
    v = entry["view"]
    q = row["question"][0][0]["content"]
    fields = []
    for j in entry["order"]:
        tool = row["function"][j]
        schema = tool["parameters"]
        names = list(schema["properties"]) if v not in ("name", "noargs") else []
        fields.append(
            (
                "" if v == "anonymous" else tool["name"],
                "" if v == "name" else tool["description"],
                " ".join(names),
            )
        )
    values = rank(q, fields)
    for key, col in values.items():
        assert col == entry["scores"][key]
    for j, x in enumerate(entry["scores"]["vote"]):
        tied = 0
        for col in values.values():
            tied += sum(int(y > col[j]) * 2 + int(y == col[j]) for y in col)
        assert x == -tied / 6


def verify_record(name, record, rows, groups, qhash):
    assert record["run"] == name and record["question_sha256"] == qhash
    assert record["revision"] == "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
    views = LAYOUT[name]
    assert len(record["entries"]) == len(rows) * len(views)
    keys = (
        LEX
        if name == "lexical"
        else NEURAL | (INTERVENTIONS if name.endswith("-pair") else set())
    )
    if name != "lexical":
        m = record["model"]
        assert m["tag"] == name[1:3] and m["block"] == 20 and m["max_copy_error"] < 1e-3
    texts = []
    checked = []
    for i, r in enumerate(rows):
        n = len(r["function"])
        base = list(range(n))
        random.Random(505101001 + i).shuffle(base)
        by_view = {}
        for j, v in enumerate(views):
            e = record["entries"][i * len(views) + j]
            order = base[1:] + base[:1] if v == "rotated" else base
            assert (e["row"], e["group"], e["view"], e["order"]) == (
                i,
                groups[i],
                v,
                order,
            )
            values = e["scores"]
            assert set(values) == keys
            for a in values.values():
                assert len(a) == n and all(math.isfinite(x) for x in a)
            if name == "lexical":
                lexical_check(r, e)
            else:
                assert isinstance(e["tokens"], int) and e["tokens"] > 0
                if "copy" in values:
                    assert (
                        max(
                            abs(x - y)
                            for x, y in zip(values["base"], values["copy"], strict=True)
                        )
                        < 1e-3
                    )
                    assert values["copy"].index(max(values["copy"])) == values[
                        "base"
                    ].index(max(values["base"]))
            texts.append(prompt(r, i, v))
            by_view[v] = e
        checked.append(by_view)
    assert (
        hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
        == record["prompt_sha256"]
    )
    return checked


def load_all(raw):
    rows, groups = parse(raw)
    digest = hashlib.sha256(raw).hexdigest()
    paths = {}
    meta = {}
    for name in LAYOUT:
        blob = (ROOT / (name + ".json.xz")).read_bytes()
        record = json.loads(lzma.decompress(blob))
        paths[name] = verify_record(name, record, rows, groups, digest)
        meta[name] = {
            "sha256": hashlib.sha256(blob).hexdigest(),
            "model": record.get("model"),
            "prompts": record["prompt_sha256"],
        }
    assert (
        meta["q06-pair"]["model"]["weights"] == meta["q06-fields"]["model"]["weights"]
    )
    for a, b in zip(paths["q06-pair"], paths["q17-pair"], strict=True):
        for v in a:
            assert a[v]["tokens"] == b[v]["tokens"]
    return rows, groups, meta, paths
