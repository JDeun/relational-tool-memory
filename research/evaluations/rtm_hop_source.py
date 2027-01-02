"""Read two pinned JSON documents. Never execute supplied functions or tool code."""

import collections
import hashlib
import json
import pathlib
import re
import sys
import unicodedata
from collections import Counter

HOP = "0a51f71a44b7025645e452123af3caf2e348301922af91778e268db0188a7fab"
MORE = "41b1c31af2546f005fd699148bc1ae68968349179941f0218ef7975596489f4a"


def unique(items):
    d = dict(items)
    if len(d) != len(items):
        raise ValueError("duplicate key")
    return d


def read(path, n, digest):
    buf = pathlib.Path(path).read_bytes()
    if len(buf) != n or hashlib.sha256(buf).hexdigest() != digest:
        raise ValueError("source mismatch")
    return json.loads(buf, object_pairs_hook=unique)


def read_sources(path1, path2):
    records = read(path1, 19720396, HOP)
    more = read(path2, 4230947, MORE)
    assert len(records) == 995 and len(more) == 1118
    for r in records:
        del r["functions"]
    return records, more


def norm(s):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold()))


def has(a, b):
    return (" " + a + " ") in (" " + b + " ")


def edges(r, strict=False, short=False):
    if r["sub_task"].keys() != r["tools"].keys():
        return []
    notes = [norm(x) for x in r["sub_task"]]
    ans = [norm(x) for x in r["sub_task"].values()]
    texts = [norm(json.dumps(r["tools"][k], ensure_ascii=False)) for k in r["sub_task"]]
    out = []
    for i, a in enumerate(ans):
        if len(a.replace(" ", "")) < (2 if short else 4) or (
            not short and not any(c.isalpha() for c in a)
        ):
            continue
        if ans.count(a) > 1 or has(a, norm(r["question"])) or has(a, notes[i]):
            continue
        hits = [j for j, s in enumerate(notes) if has(a, s)]
        if len(hits) != 1:
            continue
        if strict and any(has(a, x) for x in texts):
            continue
        out.append((i, hits[0]))
    return out


def pairs(records, more):
    if len({norm(r["question"]) for r in records}) != len(records):
        raise ValueError("duplicate host question")
    group = collections.defaultdict(list)
    for m in more:
        group[norm(m["question"])].append(m)
    for r in records:
        g = group[norm(r["question"])]
        if len(g) == 1:
            yield r, g[0]


def aligned(r, m):
    u = m["question_decomposition"]
    u = u[:2] + (u[-1]["details"] or u[2:])
    return Counter((norm(q), norm(a)) for q, a in r["sub_task"].items()) == Counter(
        (norm(x["question"]), norm(x["answer"])) for x in u
    )


def path(r):
    z = edges(r, True)
    if len(z) != 2 or len({p for edge in z for p in edge}) != 3:
        return []
    if z[0][1] == z[1][0]:
        return z
    if z[1][1] == z[0][0]:
        return z[::-1]
    return []


def eligible(r, m):
    return bool(
        aligned(r, m)
        and path(r)
        and len({norm(t["name"]) for t in r["tools"].values()}) == len(r["tools"])
        and norm(r["answer"]) == norm(m["answer"])
    )


def stats(records, more):
    links = [edges(r, True) for r in records]
    fields = [t for r in records for t in r["tools"].values()]
    matched = list(pairs(records, more))
    return {
        "hop_sha": HOP,
        "more_sha": MORE,
        "host": len(records),
        "upstream": len(more),
        "structure": {
            "fields": sorted(records[0]),
            "tasks": sum(len(r["sub_task"]) for r in records),
            "tools": len(fields),
            "unique_questions": len({norm(r["question"]) for r in records}),
            "unique_names": len({norm(t["name"]) for t in fields}),
            "unique_raw_names": len({t["name"] for t in fields}),
            "shared_order": sum(
                list(r["sub_task"]) == list(r["tools"]) for r in records
            ),
            "matched_keys": sum(
                r["sub_task"].keys() == r["tools"].keys() for r in records
            ),
            "tool_counts": dict(Counter(len(r["tools"]) for r in records)),
            "final_answer_as_words_in_question": sum(
                bool(norm(r["answer"])) and has(norm(r["answer"]), norm(r["question"]))
                for r in records
            ),
            "final_answer_as_words_in_schema": sum(
                bool(norm(r["answer"]))
                and any(
                    has(norm(r["answer"]), norm(json.dumps(t, ensure_ascii=False)))
                    for t in r["tools"].values()
                )
                for r in records
            ),
        },
        "agreement": {
            "matched": len(matched),
            "full": sum(aligned(r, m) for r, m in matched),
            "final": sum(norm(r["answer"]) == norm(m["answer"]) for r, m in matched),
            "equal_length_unexpanded": sum(
                len(r["sub_task"]) == len(m["question_decomposition"])
                for r, m in matched
            ),
        },
        "transfers": {
            "loose_including_short": sum(len(edges(r, False, True)) for r in records),
            "before_schema_filter": sum(len(edges(r)) for r in records),
            "accepted": sum(map(len, links)),
            "hist": dict(Counter(map(len, links))),
            "appearing_later": sum(i < j for z in links for i, j in z),
            "immediate_next": sum(i + 1 == j for z in links for i, j in z),
            "aligned_chain": sum(bool(aligned(r, m) and path(r)) for r, m in matched),
            "eligible": sum(eligible(r, m) for r, m in matched),
        },
    }


if __name__ == "__main__":
    print(
        json.dumps(
            stats(*read_sources(*sys.argv[1:])),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
