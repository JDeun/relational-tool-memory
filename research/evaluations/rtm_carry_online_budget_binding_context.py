"""R5269-5270. Infer the correct cause order without the outcome or a repair hint."""

import argparse
import json
import sys

import numpy as np
import rtm_carry_online_budget_cause_repair as run
import rtm_carry_online_budget_short_forecasts as source
import torch

from research.runtime.rtm_binding_trust import (
    BindingTrust,
    choose_binding,
    design,
    ridge,
    scale,
    split_evidence,
)

REG = "a5c27e46488808c2bc1315af5a57de8e137f3620"
TRAIN = (
    (
        "4531-short",
        "7dde33707fcdbf7a1007e8d640fbab9fcf1e4c8f003064b5b8ed2103d99d39ed",
        4521,
    ),
    (
        "4912-odds",
        "2a280975eda6c2595a574c7f3ce2fb14ab76fd0dee731d55b486c510a842ab04",
        4898,
    ),
)
ARMS = ("Qwen4388", "Qwen4476")
METRICS = ("forced", "falseRepair", "correctRepair", "netGain")
PHASES = ("initial", "refresh")
ROOT = run.pred.ROOT


def train_rows():
    rows = []
    reads = []
    hashes = []
    sizes = []
    assert run.pred.sha(run.pred.NORMAL) == run.pred.NORMAL_LOCK
    with np.load(run.pred.NORMAL) as normal:
        for tag, lock, first in TRAIN:
            seal = ROOT / f"rtm-autoresearch-{tag}-commitment.json"
            assert run.pred.sha(seal) == lock
            doc = json.loads(seal.read_text())
            for i in range(4):
                file = (
                    ROOT
                    / f"rtm-autoresearch-{first + i}-{tag.split('-')[1]}-scores.npz"
                )
                key = run.pred.sha(file)
                assert key == doc["files"]["research/results/" + file.name]
                hashes.append(key)
                with np.load(file) as d:
                    np.testing.assert_array_equal(d["weights"], run.pred.locks())
                    assert str(d["normal"]) == run.pred.NORMAL_LOCK
                    x = run.pred.transform(d["x"], normal)
                    z = d["scores"]
                    assert z.shape == (3, 5, 6, len(x), 2) and not z[:, :, 5].any()
                    rows.append(torch.from_numpy(x))
                    reads.append(torch.from_numpy(z[:2, :, :2].copy()))
                    sizes.append(len(x))
    return torch.cat(rows), torch.cat(reads, dim=-2), hashes, sizes


def alternatives(x):
    return torch.from_numpy(np.stack(run.versions(x.numpy())))


def discriminative(x, mu, sd):
    ctx, z = split_evidence(x)
    a = design(ctx, mu, sd, False)
    terms = torch.cat((z, z.square(), z.prod(-1, keepdim=True)), dim=-1)
    return torch.cat(
        (a[..., :1], (a.unsqueeze(-1) * terms.unsqueeze(-2)).flatten(-2)), dim=-1
    )


class Direct:
    def __init__(self, x):
        self.mu, self.sd = scale(split_evidence(x)[0])
        gram = 0
        rhs = 0
        for i, rows in enumerate(alternatives(x)):
            a = discriminative(rows, self.mu, self.sd)
            gram = gram + a.T @ a
            if i == 0:
                rhs = a.sum(0)
        self.weight = ridge(gram, rhs, 3 * len(x))

    def __call__(self, x):
        return discriminative(x, self.mu, self.sd) @ self.weight


def measures(scores, forced_only=False):
    # Benchmark supplies each received order in turn. Neither the scorer nor
    # choose_binding receives the identity of that order.
    assert scores.ndim == 2 and scores.shape[0] == 3 and torch.isfinite(scores).all()
    forced = []
    repairs = []
    for received in range(3):
        relative = scores.roll(-received, dims=0).T
        correct = (-received) % 3
        winners = relative >= relative.amax(-1, keepdim=True) - 1e-12
        forced.append(winners[:, correct].double() / winners.sum(-1))
        if not forced_only:
            choice = choose_binding(relative)
            repairs.append(
                (choice != 0 if received == 0 else choice == correct).double()
            )
    assert all(torch.equal(item, forced[0]) for item in forced[1:])
    if forced_only:
        return forced[0][:, None].numpy()
    false = repairs[0]
    correct = (repairs[1] + repairs[2]) / 2
    net = 0.1 * correct - 0.9 * false
    return torch.stack([forced[0], false, correct, net], dim=-1).numpy()


def routing(i):
    with np.load(run.pred.output(i)) as z:
        use = z["use"]
        initial = z["initial_index"].reshape(2, 256, 9)
        refresh = z["refresh_index"].reshape(2, -1, 9)
        prob = source.old.allocation(z["grid"][..., 5, 0])
    assert len(use) == 256 and refresh.shape[1] == use.sum()
    rows = {}
    for t, schedule in enumerate(source.SCHEDULES):
        for j, env in enumerate(("usual", "shifted")):
            mask = np.arange(256) // 128 == j
            for phase, index, weight in (
                ("initial", initial[t, mask], prob[t, mask]),
                ("refresh", refresh[t, mask[use]], prob[t, mask & use]),
            ):
                assert index.shape == weight.shape and weight.sum() > 0
                rows[f"{env}/{schedule}/{phase}"] = (index, weight)
    return rows


def aggregate(routing, terms):
    out = {}
    for part, (index, weight) in routing.items():
        out[part] = {
            "mass": float(weight.sum()),
            "histories": len(index),
            "sums": {
                name: (metric[index] * weight[..., None]).sum((0, 1)).tolist()
                for name, metric in terms.items()
            },
        }
    return out


def pool(panels):
    results = {}
    for k in panels[0]:
        mass = sum(row[k]["mass"] for row in panels)
        sums = [row[k]["sums"] for row in panels]
        results[k] = {}
        for name in sums[0]:
            val = sum(np.asarray(row[name]) for row in sums) / mass
            keys = METRICS[:1] if name == "discriminative" else METRICS
            results[k][name] = dict(zip(keys, val.tolist(), strict=True))
    assert len(results) == 8
    for phase in PHASES:
        sample = [
            v
            for k, v in results.items()
            if k.endswith("/" + phase) and not k.startswith("pooled/")
        ]
        assert len(sample) == 4
        results["pooled/" + phase] = {
            name: {
                metric: float(np.mean([d[name][metric] for d in sample]))
                for metric in record
            }
            for name, record in sample[0].items()
        }
    return results


def assess(results):
    counts = {}
    for arm in ARMS:
        wins = []
        for key, v in results.items():
            if key.startswith("pooled/") or not key.endswith("/refresh"):
                continue
            obs = v[arm + "/internal"]
            wins.append(
                bool(
                    obs["forced"] > v["discriminative"]["forced"] + 1e-12
                    and obs["falseRepair"] <= 0.01 + 1e-12
                    and obs["correctRepair"] >= 0.2 - 1e-12
                    and obs["netGain"]
                    > max(
                        0.0, v["conditional"]["netGain"], v[arm + "/direct"]["netGain"]
                    )
                    + 1e-12
                )
            )
        assert len(wins) == 4
        counts[arm] = {"conditions": sum(wins), "pass": all(wins)}
    return counts


def fit(x, signals, internal):
    base = {
        "conditional": BindingTrust(x),
        "marginal": BindingTrust(x, marginal=True),
        "discriminative": Direct(x),
    }
    if internal:
        base["off"] = BindingTrust(x, x.new_zeros((len(x), 2)))
        for j, arm in enumerate(ARMS):
            for m, name in enumerate(run.KINDS):
                base[arm + "/" + name] = [BindingTrust(x, k) for k in signals[j, :, m]]
    return base


def evaluate(base, rows, signals=None):
    outputs = {}
    score = base["conditional"](rows)
    outputs["conditional"] = measures(score)
    outputs["marginal"] = measures(base["marginal"](rows))
    outputs["discriminative"] = measures(base["discriminative"](rows), True)
    if signals is not None:
        ref = base["off"](rows, rows.new_zeros((*rows.shape[:2], 2)))
        torch.testing.assert_close(ref, score, rtol=1e-12, atol=1e-12)
        outputs["off"] = measures(ref)
        np.testing.assert_array_equal(outputs["off"], outputs["conditional"])
        for j, arm in enumerate(ARMS):
            for m, name in enumerate(run.KINDS):
                key = arm + "/" + name
                stats = [
                    measures(model(rows, signals[:, j, k, m]))
                    for k, model in enumerate(base[key])
                ]
                outputs[key] = np.mean(stats, axis=0)
    return outputs


@torch.no_grad()
def report(internal):
    x, signals, hashes, sizes = train_rows()
    base = fit(x, signals, internal)
    panels = []
    inputs = []
    clean = {z.tobytes() for z in x.numpy()}
    overlap = []
    for i in range(4):
        z, _ = run.original(i)
        overlap.append(sum(row.tobytes() in clean for row in z))
        rows = alternatives(torch.from_numpy(z))
        inputs.append(run.pred.sha(run.pred.output(i)))
        extra = None
        if internal:
            with np.load(run.PATH) as reads:
                run.check(i, reads)
                np.testing.assert_array_equal(reads[f"writes{i}"], rows.numpy())
                extra = torch.from_numpy(reads[f"panel{i}"])
        outputs = evaluate(base, rows, extra)
        panels.append(aggregate(routing(i), outputs))
        print(i, len(z), file=sys.stderr, flush=True)
    result = pool(panels)
    doc = {
        "run": 5270 if internal else 5269,
        "registration": REG,
        "training": hashes,
        "sizes": sizes,
        "inputs": inputs,
        "identicalFeatureRows": overlap,
        "panels": panels,
        "results": result,
    }
    if internal:
        archive = ROOT / "rtm-autoresearch-5269-binding-context.json"
        prior = json.loads(archive.read_text())
        assert prior["training"] == hashes and prior["inputs"] == inputs
        for k, parts in prior["results"].items():
            for name, data in parts.items():
                assert result[k][name] == data
        doc.update(
            baseline=run.pred.sha(archive),
            reads=run.pred.sha(run.PATH),
            decisions=assess(result),
        )
    return doc


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--internal", action="store_true")
    print(json.dumps(report(p.parse_args().internal), sort_keys=True, allow_nan=False))
