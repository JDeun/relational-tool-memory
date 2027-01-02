"""Predict API calls for the blind splits. Labels never enter predict()."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter

import massive_model
import rtm_qwen3_stream as qwen
import torch
from massive_folds import dataset, normalize, order


def lexical(descriptions, queries):
    def features(s):
        v = normalize(s)
        return Counter(
            v[j : j + width] for width in range(2, 5) for j in range(len(v) - width + 1)
        )

    bank = [features(s) for s in descriptions]
    df = Counter(key for x in bank for key in x)

    def encode(row):
        rep = {
            k: v * (1 + math.log((1 + len(bank)) / (1 + df[k])))
            for k, v in row.items()
            if k in df
        }
        mag = math.sqrt(sum(x * x for x in rep.values())) or 1
        return {k: v / mag for k, v in rep.items()}

    docs = [encode(x) for x in bank]
    return [
        [sum(v * doc.get(k, 0) for k, v in q.items()) for doc in docs]
        for q in (encode(features(s)) for s in queries)
    ]


def slot_table(dev):
    table = {}
    for r in dev:
        for key, values in r.args.items():
            table.setdefault((r.query.lang, key), set()).update(v for v in values if v)
    return {k: sorted(v, key=lambda s: (-len(s), s)) for k, v in table.items()}


def extract(q, spec, bank):
    args = {}
    for key in spec["parameters"]["properties"]:
        for value in bank.get((q.lang, key), ()):
            if value in q.text:
                args[key] = value
                break
    return args


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def predict(tag, network, schema, dev, queries):
    names = list(schema)
    descriptions = [k + " " + schema[k]["description"] for k in names]
    labels = [names.index(r.name) for r in dev]
    train = [r.query.text for r in dev]
    texts = [q.text for q in queries]

    def progress(i):
        print("block", i, file=sys.stderr, flush=True)

    scores, proof = massive_model.run_model(
        network, descriptions, train, labels, texts, progress
    )
    scores["lexical"] = lexical(descriptions, texts)
    bank = slot_table(dev)
    # Freeze all candidate arguments as a digest, without publishing utterances.
    arguments = [[extract(q, schema[k], bank) for k in names] for q in queries]
    return {
        "tag": tag,
        "model": qwen.DIGEST[tag],
        "schema": fingerprint(schema),
        "args": fingerprint(arguments),
        "queries": fingerprint([(q.lang, q.text) for q in queries]),
        "scores": scores,
        "proof": proof,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("tag", choices=("06", "17"))
    parser.add_argument("--path")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(472101001)
    schema, folds, report = dataset(args.root)
    # Mix both evaluations and sort by input content alone, without the family or label.
    rows = sorted(folds["A"] + folds["B"], key=order)
    queries = [r.query for r in rows]
    dev = folds["dev"]
    del rows, folds
    with torch.no_grad():
        result = predict(args.tag, qwen.load(args.tag, args.path), schema, dev, queries)
    result["split"] = fingerprint(report)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
