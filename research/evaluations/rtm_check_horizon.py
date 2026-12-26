"""R813. Replay each non-target verification up to, but excluding, the next decision."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import rtm_internal_selector as selector
import torch

probe, profile, b, ROOT = selector.probe, selector.profile, selector.b, selector.ROOT
REF = ROOT / "rtm-autoresearch-783-selector.json"
ARCHIVE = ROOT / "rtm-autoresearch-813-paths.json.gz"


def branch(model, rows, point, reply):
    state = deepcopy(model)
    pred = []
    for i, (obs, base, p, _) in enumerate(rows):
        state.observe(obs, base)
        mass = profile.finish(state, obs, point if i == 0 else p, reply if i == 0 else None)
        pred.append(float(mass[1::2].sum()))
    return state, pred


def replay():
    samples = selector.tasks()
    arc = probe.read()
    extra = b.fresh.read(ROOT / "rtm-autoresearch-782-extra.json.gz")
    result = []
    covered = set()
    for scope, (args, replies, ref, labels) in enumerate(probe.panels(arc, extra)):
        first, prior, rows, slots, surveys, keys = args
        model = profile.noise.causes.Filter(torch.lerp(prior, first, 0.5), prior)
        times = sorted(slots)
        assert len(times) == 8
        model, prefix = branch(model, rows[: times[0]], rows[0][2], None)
        path = list(prefix)
        for start, stop in zip(times, times[1:] + [64], strict=True):
            targets = keys[start:stop]
            assert stop > start and len(set(targets)) == stop - start and covered.isdisjoint(targets)
            covered.update(targets)
            candidates = [p for p in range(4) if p != surveys[start][2]]
            selected = candidates.index(ref[start]["choices"]["value"])
            task = samples[len(result)]
            assert selected == task["choice"] and int(labels[start]) == task["label"]
            branches = [branch(model, rows[start:stop], j + 1, replies[start, p]) for j, p in enumerate(candidates)]
            pred = np.asarray([v for _, v in branches])
            np.testing.assert_allclose(pred[:, 0], task["forecasts"], rtol=0, atol=1e-10)
            model, values = branches[selected]
            path.extend(values)
            result.append(
                {
                    "scope": scope,
                    "start": start,
                    "stop": stop,
                    "profiles": candidates,
                    "targets": targets,
                    "sample": task,
                    "predictions": pred.tolist(),
                    "labels": labels[start:stop].tolist(),
                }
            )
        np.testing.assert_allclose(path, [r["direct"]["value"] for r in ref], rtol=0, atol=1e-10)
    assert len(result) == 256 and len(covered) == sum(len(row["labels"]) for row in result)
    return {"source": arc["seal"], "windows": result}


def losses(windows):
    matrix = [(np.asarray(row["predictions"]) - np.asarray(row["labels"])) ** 2 for row in windows]
    return (
        np.stack([m[:, 0] for m in matrix]),
        np.stack([m.sum(-1) for m in matrix]),
        np.array([m.shape[1] for m in matrix]),
    )


def score(windows):
    ref = json.loads(REF.read_bytes())
    immediate, whole, lengths = losses(windows)
    choices = {k: np.asarray(v) for k, v in ref["choices"].items()}
    direct = choices["direct"]
    np.testing.assert_array_equal(direct, [r["sample"]["choice"] for r in windows])
    choices["firstBest"] = selector.select(-immediate, direct)
    choices["intervalBest"] = selector.select(-whole, direct)
    stats = {}
    for k, choice in choices.items():
        take = np.arange(len(choice)), choice
        head = float(immediate[take].mean())
        if k in ref["brier"]:
            assert abs(head - ref["brier"][k]) < 1e-10
        stats[k] = {
            "first": head,
            "interval": float(whole[take].sum() / lengths.sum()),
            "later": float((whole - immediate)[take].sum() / (lengths.sum() - len(lengths))),
        }
    assert abs(stats["firstBest"]["first"] - ref["brier"]["oracle"]) < 1e-10
    different = choices["firstBest"] != choices["intervalBest"]
    assert not different[lengths == 1].any()
    gain = stats["firstBest"]["interval"] - stats["intervalBest"]["interval"]
    return {
        "run": 813,
        "newTargets": 0,
        "scopes": 32,
        "decisions": len(lengths),
        "covered": int(lengths.sum()),
        "excludedPrefix": 2048 - int(lengths.sum()),
        "singletons": int((lengths == 1).sum()),
        "different": int(different.sum()),
        "differentFraction": float(different.mean()),
        "brier": stats,
        "gain": gain,
        "advance": bool(different.mean() >= 0.1 and gain >= 0.001),
    }


def read():
    data = b.fresh.read(ARCHIVE)
    ref = json.loads((ROOT / "rtm-autoresearch-813-horizon.json").read_bytes())
    assert ref["source"] == data["source"] and ref["sha256"] == b.decoder.sha256_file(ARCHIVE)
    return data["windows"]


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = replay()
    report = score(data["windows"])
    b.fresh.write(args.output, data)
    b.decoder.print_report(report | {"source": data["source"], "sha256": b.decoder.sha256_file(args.output)})
