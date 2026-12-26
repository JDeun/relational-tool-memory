"""R806–807. Predict unseen source groupings on a fresh, precommitted test."""

import argparse
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np
import rtm_notice_partition as partition
import torch

from rtm_model.revision_evidence import digest

study = partition.run.study
b, trial = study.b, study.trial
RUNS = (806, 807)
SPLITS = ("peer806a", "peer806b")


@contextmanager
def witnesses(outcome_seal=None):
    args = ("--fixture", str(trial.fixture.run))
    if outcome_seal is not None:
        args += ("--outcome-seal", outcome_seal)
    with (
        trial.persistent_http_tool(
            publication=trial.product.PUBLICATION,
            endpoint=trial.product.PATH,
            provider=partial(trial.provider, "openapi", outcome_seal=outcome_seal),
        ) as http,
        trial.grouped.mcp_tool(__file__, arguments=args, structured=True) as mcp,
    ):
        yield {"openapi": http, "mcp": mcp}


@contextmanager
def fresh_domains():
    # Keep the original provider versions for their intervention rules.
    # The new namespace changes request identifiers, policy draws and receipt keys.
    old = trial.SPLITS, trial.FIXTURES, trial.witnesses, trial.fixture
    trial.SPLITS = SPLITS
    trial.FIXTURES = trial.FIXTURES | {
        795: trial.Fixture(
            795,
            trial.EXTENDED_TOOLS,
            {"openapi": ("subject", "codec_key"), "mcp": ("record", "stage_id")},
            trial.extended_parse,
        ),
        796: trial.Fixture(
            796,
            trial.EXTENDED_TOOLS,
            {"openapi": ("value", "source_index"), "mcp": ("datum", "format_key")},
            trial.extended_parse,
        ),
    }
    trial.witnesses = witnesses
    try:
        yield
    finally:
        trial.SPLITS, trial.FIXTURES, trial.witnesses, trial.fixture = old


def assignments():
    rng = np.random.default_rng(80601)
    order = np.stack([rng.permutation(32) for _ in range(512)])
    swap = rng.random(order.shape) < 0.5
    u = rng.random(order.shape)
    change = rng.integers(2, 7, (512, 1))
    order, swap, u = (np.vstack(p).reshape(1024, 8, 4) for p in ((order, order), (swap, ~swap), (u, u)))
    relative = np.arange(8) - np.vstack([change, change])
    after = relative[..., None] >= 0

    def pair_rate(n):
        idx = np.argsort(rng.random((512, n, 4)), axis=-1)
        return np.where(np.vstack([idx, idx]) < 2, 0.85, 0.15)

    rates = {
        "high": 0.85,
        "random": 0.5,
        "low": 0.15,
        "drop": np.where(after, 0.15, 0.85),
        "recovery": np.where(after, 0.85, 0.15),
        "mixed": pair_rate(1),
        "shuffled": pair_rate(8),
    }
    return order, swap, u, relative, rates


def correct_partition(rate):
    partners = rate[:, 0, 1:] == rate[:, 0, :1]
    assert np.all(partners.sum(-1) == 1)
    return 1 + np.argmax(partners, axis=-1)


def forecasts(traces):
    order, swap, u, relative, rates = assignments()
    panel = np.asarray(traces)[order, swap.astype(int)]
    a, c, d, r = np.moveaxis(panel[..., :8, :], -1, 0)
    np.testing.assert_allclose(d, c + r * (a - c), rtol=0, atol=1e-10)
    last = panel[..., -1, 3]
    for name, rate in rates.items():
        match = (u < rate) ^ swap
        h, starts = partition.model(np.where(match[..., None], r, 1 - r), np.where(match, last, 1 - last))
        preds = {"ignore": d}
        for k, v in h.items():
            prior = np.where(match[..., None], v, 1 - v)
            preds[k] = c + study.method.trial.cue.update(r, prior) * (a - c)
        prior = None
        if name == "mixed":
            actual = correct_partition(rate)
            prior = starts[np.arange(len(order)), -1, actual]
            # This diagnostic is evaluated only after the blind forecasts have been built.
            preds["knownPartition"] = np.stack([preds[k] for k in partition.PARTITIONS])[actual, np.arange(len(order))]
        assert all(v.shape == (1024, 8, 4, 8) and np.all((v >= 0) & (v <= 1)) for v in preds.values())
        yield name, preds, order, relative, prior


def commitment(traces):
    return {
        name: {k: sha256(np.rint(v * 1e9).astype("<i8").tobytes()).hexdigest() for k, v in preds.items()}
        for name, preds, *_ in forecasts(traces)
    }


def sources():
    return study.sources() | {
        p.name: b.decoder.sha256_file(p)
        for p in (
            Path(__file__),
            Path(partition.__file__),
            Path(partition.run.__file__),
            Path(partition.peers.__file__),
        )
    }


def verify(arc, weights):
    sealed = arc["sealed"]
    assert digest(sealed) == arc["seal"] and sealed["weights"] == weights.digest
    assert sealed["sources"] == sources() and sealed["runs"] == list(RUNS)
    data = sealed["data"]
    again = study.collect(weights, data["groups"])
    assert again["attempts"] == data["attempts"] and again["novel"] == data["novel"]
    np.testing.assert_allclose(again["traces"], data["traces"], rtol=0, atol=1e-10)
    assert commitment(data["traces"]) == sealed["predictions"]


def audit(arc):
    data = arc["sealed"]["data"]
    labels, ids = [], []
    assert len(arc["outcomes"]) == 32
    for version in study.RUNS:
        trial.select_fixture(version)
        for scope in data["groups"][str(version)]:
            meta = scope["meta"]
            packets = arc["outcomes"][meta["name"]]
            ids.extend(p["receipt"]["attempt"] for p in packets)
            labels.append(
                [
                    trial.verified_outcome(meta, row, p, arc["seal"], scope["split"])
                    for row, p in zip(scope["rows"], packets, strict=True)
                ]
            )
    assert len(ids) == len(set(ids)) == 2048 and digest(ids) == data["attempts"]

    results = {}
    for name, preds, order, relative, prior in forecasts(data["traces"]):
        target = np.asarray(labels)[order, :8]
        novel = np.asarray(data["novel"])[order]
        at = relative == 0 if name in ("drop", "recovery") else np.ones_like(relative, dtype=bool)
        loss = {k: ((v - target) ** 2)[at] for k, v in preds.items()}
        brier = {k: float(v.mean()) for k, v in loss.items()}
        gain = {k: v - brier["learned"] for k, v in brier.items() if k != "learned"}
        unseen = {k: float((v - loss["learned"])[novel[at]].mean()) for k, v in loss.items() if k != "learned"}
        row = {"brier": brier, "gain": gain, "novel": unseen}
        if name == "mixed":
            row["pass"] = gain["pooled"] >= 0.001 and gain["ignore"] >= 0.0005
            row["correctPrior"] = float(prior.mean())
            row["relationPass"] = row["correctPrior"] > 1 / 3 and gain["independent"] >= 0.0005
        elif name in ("random", "shuffled"):
            row["pass"] = gain["ignore"] >= -0.0005
        else:
            row["pass"] = gain["pooled"] >= -0.0005
        results[name] = row
    return {
        "runs": list(RUNS),
        "providerRules": list(study.RUNS),
        "splits": list(SPLITS),
        "seal": arc["seal"],
        "targets": len(ids),
        "earlyTargets": 256,
        "scopes": 32,
        "inspections": 1024,
        "rechecks": 256,
        "seed": 80601,
        "orders": 1024,
        "simulatedNotices": True,
        "scenarios": results,
        "policyPass": all(row["pass"] for row in results.values()),
        "relationPass": results["mixed"]["relationPass"],
        "releaseEligible": False,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", nargs="?", choices=("seal", "outcomes", "audit"))
    p.add_argument("--data", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--published")
    p.add_argument("--stdio", action="store_true")
    p.add_argument("--fixture", type=int, choices=study.RUNS)
    p.add_argument("--outcome-seal")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.stdio:
        trial.select_fixture(args.fixture)
        trial.grouped.stdio(
            partial(trial.provider, "mcp", outcome_seal=args.outcome_seal),
            name="Peer parser witness",
            structured=True,
            payload_model=trial.product.Envelope,
        )
        return
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    if args.mode == "seal":
        data = study.collect(weights, {}, True)
        sealed = {
            "weights": weights.digest,
            "sources": sources(),
            "data": data,
            "runs": list(RUNS),
            "predictions": commitment(data["traces"]),
        }
        arc = {"seal": digest(sealed), "sealed": sealed}
        verify(arc, weights)
        b.fresh.write(args.output, arc)
        b.decoder.print_report(
            {
                "runs": list(RUNS),
                "commitment": arc["seal"],
                "predictions": sealed["predictions"],
                "archive": b.decoder.sha256_file(args.output),
                "attempts": data["attempts"],
            }
        )
        return
    arc = b.fresh.read(args.data)
    verify(arc, weights)
    if args.mode == "outcomes":
        assert arc["seal"] == args.published and "outcomes" not in arc
        outcomes = b.decoder.excursion.outcomes(arc["sealed"], arc["seal"], study.RUNS)
        b.fresh.write(args.output, arc | {"outcomes": outcomes})
    else:
        b.decoder.print_report(audit(arc))


if __name__ == "__main__":
    with fresh_domains():
        main()
