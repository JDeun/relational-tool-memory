"""Prepare a deterministic CC BY 4.0 subset. Use the viewer's flattened schema."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from random import Random

SEED = 496101001
BASE = "https://datasets-server.huggingface.co/rows?dataset=henryzhongsc%2FMQuAKE-Remastered&config=default&split=CF6334&offset={}&length=100"
FILE = Path("research/results/rtm-bridge-499/cases.json")


def head(tok, name):
    return tok.encode(" " + name, add_special_tokens=False)[0]


def aliases(h):
    return {
        x.strip().casefold() for x in [h["answer"], *h["answer_alias"]] if x.strip()
    }


def visible(q, sub, hidden):
    return q.count(sub) == 1 and not any(x.casefold() in q.casefold() for x in hidden)


def extract(r, tok):
    split = r["split"]["6334"]
    if "test_edited" not in split or "train_edited" in split:
        return "split"
    a, b = r["single_hops"], r["new_single_hops"]
    t, u = r["orig_triples"], r["new_triples"]
    if (
        len(r["requested_rewrite"]) != 1
        or not len(a) == len(b) == len(t) == len(u) == 2
        or r["edit_triples"] != u[:1]
    ):
        return "shape"
    e = r["requested_rewrite"][0]
    if not (
        t[0][:2] == u[0][:2]
        and t[0][1] == e["relation_id"]
        and t[0][2] == e["target_true_id"]
        and u[0][2] == e["target_new_id"]
        and t[1][1] == u[1][1]
        and t[0][2] == t[1][0]
        and u[0][2] == u[1][0]
        and t[1][2] != u[1][2]
    ):
        return "edge"
    sub = e["subject"]
    names = [[x["answer"] for x in pair] for pair in zip(a, b, strict=True)]
    if (
        names
        != [[e["target_true_str"], e["target_new_str"]], [r["answer"], r["new_answer"]]]
        or r["orig_triples_labeled"][0][0] != sub
    ):
        return "alignment"
    hidden = names[0] + names[1]
    if len(set(hidden)) != 4 or any(
        aliases(i) & aliases(j) for i, j in zip(a, b, strict=True)
    ):
        return "alias"
    natural = next((q for q in r["questions"] if visible(q, sub, hidden)), None)
    outer = [h[1]["question"] for h in (a, b)]
    if (
        not natural
        or not visible(a[0]["question"], sub, hidden)
        or any(q.count(v) != 1 for q, v in zip(outer, names[0], strict=True))
    ):
        return "mention"
    templates = [q.replace(v, "<entity>") for q, v in zip(outer, names[0], strict=True)]
    rel = r["orig_triples_labeled"][0][1]
    if templates[0] != templates[1] or not visible(
        templates[0].replace("<entity>", f"the {rel} of {sub}"), sub, hidden
    ):
        return "template"
    heads = [[head(tok, v) for v in pair] for pair in names]
    if any(i == j for i, j in heads):
        return "first_token"
    return {
        "id": r["case_id"],
        "subject": sub,
        "relation": rel,
        "edges": [t[0][1], t[1][1]],
        "first": a[0]["question"],
        "natural": natural,
        "outer": templates[0],
        "names": names,
        "heads": heads,
        "copy": head(tok, sub),
    }


def prepare(folder, tok):
    cases = []
    seen = set()
    counts = Counter()
    pages = {}
    for start in range(0, 3000, 100):
        data = json.loads((folder / f"page{start}.json").read_bytes())["rows"]
        assert len(data) == 100
        pages[str(start)] = hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        for i, row in enumerate(data, start):
            assert not row["truncated_cells"] and row["row_idx"] == i
            chosen = extract(row["row"], tok)
            if isinstance(chosen, str):
                counts[chosen] += 1
                continue
            keys = {
                chosen["subject"].casefold(),
                chosen["natural"].casefold(),
                chosen["outer"]
                .replace(
                    "<entity>", "the " + chosen["relation"] + " of " + chosen["subject"]
                )
                .casefold(),
            }
            if seen & keys:
                counts["duplicate"] += 1
                continue
            seen.update(keys)
            cases.append(chosen)
    Random(SEED).shuffle(cases)
    return {
        "credit": "MQuAKE-Remastered, https://huggingface.co/datasets/henryzhongsc/MQuAKE-Remastered, https://creativecommons.org/licenses/by/4.0/ . Adapted counterfactual research subset with masked templates and token IDs. Fictional edits.",
        "url": BASE,
        "pages": pages,
        "excluded": counts,
        "cases": cases,
    }


if __name__ == "__main__":
    from rtm_qwen3_stream import load

    result = prepare(Path(sys.argv[1]), load("06")[1])
    assert len({c["id"] for c in result["cases"]}) == len(result["cases"]) >= 8
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
