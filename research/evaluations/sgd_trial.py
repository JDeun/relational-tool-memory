"""Run the frozen split without passing any evaluation states to the model."""

import argparse
import hashlib
import json
import sys

import numpy as np
import rtm_qwen3_stream as qwen
import sgd_attention as model
import sgd_pointer as pointer
import torch
from sgd_control import controls
from sgd_source import dataset


def public(records):
    train = [d for d, _, _ in records["train"]]
    supervision = [state for _, _, state in records["train"]]
    tests = [
        d[i] for split in ("dev", "test") for i in range(2) for d in records[split]
    ]
    return train, supervision, tests + [d for d, _ in controls()]


def predict(network, train, supervision, tests):
    def progress(i):
        print("block", i, file=sys.stderr, flush=True)

    features, proof = model.encode(network, train + tests, supervision, progress)
    n = len(train)
    full = pointer.fit(train, supervision, features["full"][:n])
    bare = pointer.fit(train, supervision, features["bare"][:n])
    assert np.isfinite(full).all() and np.isfinite(bare).all()
    proof["weights"] = {"full": full.tolist(), "bare": bare.tolist()}
    out = {
        k: pointer.predict(bare if k == "bare" else full, tests, v[n:])
        for k, v in features.items()
    }
    out["latest"] = pointer.predict(full, tests, features["full"][n:], latest=True)
    return out, proof


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("tag", choices=("06", "17"))
    parser.add_argument("--path")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(474101001)
    data, sampling = dataset(args.root)
    train, supervision, tests = public(data)
    del data
    network = qwen.load(args.tag, args.path)
    predictions, proof = predict(network, train, supervision, tests)
    report = {
        "model": qwen.DIGEST[args.tag],
        "tag": args.tag,
        "sample": hashlib.sha256(
            json.dumps(sampling, sort_keys=True).encode()
        ).hexdigest(),
        "predictions": predictions,
        "proof": proof,
    }
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
