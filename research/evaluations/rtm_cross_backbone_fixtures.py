"""Replay signed RTM evidence and select fixed public R671 prompts."""

import argparse
import gzip
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import rtm_active_approval_structure as experiment
import rtm_product_revision_prospective as trial
from pyarrow import parquet

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import RevisionWeights

SEAL = "dea29c532de654447308eed5b2a68144c690b6cf75941715fe3fab73c76e86a0"
LANGUAGES = ("eng_Latn", "spa_Latn", "jpn_Jpan", "kor_Hang")


def order(rows, key, suite):
    return sorted(rows, key=lambda row: digest(["rtm/671/public", suite, row[key]]))


def question(identity, stem, options, answer):
    assert len(options) == 4 and 0 <= answer < 4
    choices = "\n".join(f"{letter}. {option}" for letter, option in zip("ABCD", options, strict=True))
    return {"id": str(identity), "prompt": f"{stem}\n{choices}\nAnswer:", "label": answer}


def public_fixtures(root):
    arc = []
    for row in parquet.read_table(root / "arc.parquet").to_pylist():
        labels = row["choices"]["label"]
        if len(labels) == 4 and row["answerKey"] in labels:
            arc.append(question(row["id"], row["question"], row["choices"]["text"], labels.index(row["answerKey"])))
    mmlu = defaultdict(list)
    for row in parquet.read_table(root / "mmlu.parquet").to_pylist():
        mmlu[row["subject"]].append(question(digest([row["subject"], row["question"]]), row["question"],
                                             row["choices"], row["answer"]))
    assert len(mmlu) == 57 and len(arc) >= 128
    suites = {"ARC-Challenge": order(arc, "id", "arc")[:128],
              "MMLU": [row for name, rows in sorted(mmlu.items()) for row in order(rows, "id", name)[:4]]}
    assert len(suites["MMLU"]) == 228
    for lang in LANGUAGES:
        with (root / f"{lang}.jsonl").open() as stream:
            entries = [json.loads(line) for line in stream]
        rows = [question(digest([row["link"], row["question_number"], row["question"]]),
                         row["flores_passage"] + "\n\n" + row["question"],
                         [row[f"mc_answer{i}"] for i in range(1, 5)], int(row["correct_answer_num"]) - 1)
                for row in entries]
        assert len(rows) >= 64 and len({row["id"] for row in rows}) == len(rows)
        suites[f"Belebele/{lang}"] = order(rows, "id", lang)[:64]
    return suites


def signed_fixtures(archive, weights):
    with gzip.open(archive, "rt") as stream:
        tape = json.load(stream)
    sealed = tape["sealed"]
    assert tape["seal"] == SEAL == digest(sealed)
    assert sealed["bundleSha256"] == weights.digest and len(sealed["scopes"]) == 16
    cases = []
    for entry in sealed["scopes"]:
        meta, split, group = (entry[key] for key in ("meta", "split", "group"))
        evidence = trial.calibration_masks(meta, entry["events"], split, group)
        posterior, reset = weights.posterior(evidence), trial.end_only(evidence)
        for row, outcome in zip(entry["rows"], tape["outcomes"][meta["name"]], strict=True):
            scores, _ = trial.audit_forecast(row, meta, split, group, weights, posterior, reset)
            query, target = row["query"], row["target"]
            gate, route, states = trial.verified_pair(query["current"], meta, query["instance"], query["attempt"],
                                                     trial.AFTER, target)
            masses = weights.relations(posterior, gate, route, target, states)[0].tolist()
            actual = trial.verified_outcome(meta, row, outcome, SEAL, split)
            tool = trial.TOOLS[experiment.coordinates(row["episode"])[3] - 3]
            cases.append({"split": split, "scope": meta["name"], "attempt": query["attempt"],
                          "novel": experiment.PANELS[group].startswith("novel/"), "tool": tool, "route": route,
                          "cue": target % 2, "masses": masses, "observed": actual, "controls": scores})
    assert len(cases) == len({case["attempt"] for case in cases}) == 1024
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arc_digest = sha256((args.public / "arc.parquet").read_bytes()).hexdigest()
    assert arc_digest == "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
    weights = RevisionWeights.load(args.weights)
    fixtures = {"signed": signed_fixtures(args.archive, weights), "public": public_fixtures(args.public),
                "signedSeal": SEAL, "weightsSha256": weights.digest,
                "mmluRevision": (args.public / "mmlu-revision").read_text().strip(),
                "publicInputs": {path.name: sha256(path.read_bytes()).hexdigest()
                                 for path in sorted(args.public.iterdir()) if path.is_file()}}
    args.output.write_text(json.dumps(fixtures, sort_keys=True, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
