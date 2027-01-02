"""Train on randomized observational logs. Seal a whole replication before scoring."""

import argparse
import gc
import json

import numpy as np
import torch
from crew_direct import Direct
from crew_memory import bridge, fit
from crew_policy import solve
from crew_world import SEEDS, Record, reference, test_world, training

TAGS = ("qwen", "gemma")
VARIANTS = ("inside", "late", "off", "negative", "hold", "refit", "bare")


def tables(law):
    return {k: v.tolist() for k, v in zip(("r", "y", "z"), law, strict=True)}


def play(world, law):
    a, f, g, _ = solve(*law, world.costs)
    return {**tables(law), "trace": world.play(a, f, g).tolist()}


def evaluate(world, infer):
    log = Record(world.past)
    result = play(world, infer(world.past))
    result["edit"] = play(world, infer(log.events()))
    log.retract(1)
    result["undo"] = play(world, infer(log.events()))
    log.restore(1)
    result["redo"] = play(world, infer(log.events()))
    return result


def predict(model, mode, past):
    pieces = [model.predict(past[i : i + 32], mode) for i in range(0, len(past), 32)]
    return tuple(np.concatenate(cols, axis=0) for cols in zip(*pieces, strict=True))


def neural(data, split, tag, world):
    block, digest = bridge(tag)
    models = {mode: fit(block, split, data, mode) for mode in ("inside", "late", "off")}
    assert len({sum(p.numel() for p in m.parameters()) for m in models.values()}) == 1
    meta = {
        "sha256": digest,
        "channels": block.ix.tolist(),
        "trainable": sum(p.numel() for p in models["inside"].parameters()),
    }
    methods = {}
    for variant in VARIANTS:
        key = {"refit": "late", "bare": "off"}.get(variant, "inside")
        read = {"refit": "late", "bare": "off"}.get(variant, variant)

        def infer(past, model=models[key], mode=read):
            return predict(model, mode, past)

        methods[tag + "_" + variant] = evaluate(world, infer)
    return methods, meta


def run(split):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEEDS[split])
    data = training(split)
    direct = Direct(*data)
    world = test_world(split)
    methods = {"direct": evaluate(world, direct.predict)}
    meta = {}
    for tag in TAGS:
        rows, meta[tag] = neural(data, split, tag, world)
        methods.update(rows)
        gc.collect()
    ideal = reference(world.start, world.group, 0.55, 0.84)
    methods["oracle"] = play(world, ideal)
    return {
        "split": split,
        "backbones": meta,
        "methods": methods,
        "oracle": tables(ideal),
        **{k: x.tolist() for k, x in vars(world).items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["a", "b"])
    print(
        json.dumps(
            run(parser.parse_args().split),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
