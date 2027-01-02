"""R1324-31. Reuse signed observations and request only selected non-target fields."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np
import rtm_trust_joint_panel as trial
import rtm_trust_joint_read as read
import torch

sites, b, digest, panel = read.sites, trial.b, trial.digest, trial.panel
provider = trial.fresh.provider
checks = read.cap.checks
PRICES = "752f92e049f71e99a8df140eb3974784665fa53b2dd61c4b0be60677cce15c6e"
SITE = trial.root / "rtm-autoresearch-1324-sites.json.gz"
PRED = trial.root / "rtm-autoresearch-1324-predictions.json.gz"


class Replies:
    def __init__(self, src, channel, folder, calls, cached, identity):
        self.src = src
        self.channel = channel
        self.folder = folder
        self.calls = calls
        self.cached = cached
        self.identity = identity
        self.packets = {}
        self.bits = {}

    def __getitem__(self, t):
        if t in self.bits:
            return self.bits[t]
        src = self.src
        ch = self.channel
        assert t in src.visible and ch in ("degraded", "confirm")
        row = src.scope["rows"][t]
        src.call = None
        missing = ch not in row
        if missing:
            if self.cached is not None:
                row[ch] = self.cached[str(t)]
            else:
                v, g, lock = self.identity
                path = self.folder / f"{v}-{g}-{t}-{ch}.json.gz"
                if path.exists():
                    previous = b.fresh.read(path)
                    assert previous["lock"] == lock
                    row[ch] = previous["packets"]
                else:
                    with path.with_suffix(".started").open("x") as marker:
                        marker.write(lock)
                    src.call = self.calls[src.meta["source"]]
        bit = int(checks.read(src, t, ch))
        assert bit in (0, 1) and len(row[ch]) == 2
        if missing:
            if src.call is not None:
                b.fresh.write(path, {"lock": lock, "packets": row[ch]})
            self.packets[str(t)] = row[ch]
        self.bits[t] = bit
        return bit


def select(args, h, answers, table, means):
    arms = {}
    for k in sites.ARMS:
        used, z = sites.schedule(args, h, answers, k, table, means)
        steps = list(used)
        r = list(used.values())
        limited = dict(zip(steps[:7], r[:7], strict=True))
        fake, other = sites.schedule(args, h, limited, k, table, means, 1 - r[-1])
        assert list(fake) == steps
        np.testing.assert_array_equal(z[: steps[-1]], other[: steps[-1]])
        arms[k] = sites.prior(args, h, steps, r[:7]) | {
            "steps": steps,
            "replies": r,
            "joint": z.tolist(),
        }
    needed = sorted({a["steps"][j] for a in arms.values() for j in a["picks"].values()})
    return {"arms": arms, "wanted": needed, "packets": answers.packets}


def confirm(args, h, answers, signed):
    bits = {t: answers[t] for t in signed["wanted"]}
    out = {}
    for k, a in signed["arms"].items():
        for gate in sites.GATES:
            t = a["steps"][a["picks"][gate]]
            out[k + "_" + gate] = read.apply(args, h, a, gate, {t: bits[t]}.__getitem__)
    assert len(bits) == len(answers.packets)
    return {"paths": out, "packets": answers.packets}


def cohort(entry, folder=None, saved=None, selection=None):
    assert (saved is None) != (folder is None)
    v = entry["version"]
    i = trial.VERSIONS.index(v)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    h = panel.source.learn()[0][3]
    table, means = sites.prices()
    reference = b.fresh.read(sites.PATH)
    assert digest(reference) == PRICES and reference["means"] == means
    for k, x in table.items():
        np.testing.assert_array_equal(reference["prices"][k], x)
    select_state = panel.source.plan.select
    channel = "degraded" if selection is None else "confirm"
    lock = digest(entry if selection is None else selection)
    rows = []
    with trial.fresh.active(v):
        states = select_state.initial_states(weights, entry, i, entry["matched"], 2)
        for run in (795, 796):
            provider.select_fixture(run)
            with provider.witnesses() if saved is None else nullcontext(None) as calls:
                for s in entry["data"]["groups"][str(run)]:
                    g = len(rows)
                    initial, items, ledger = next(states)
                    model = select_state.state(initial)
                    obs = [(a.numpy(), c.numpy(), p, w) for a, c, p, w in items]
                    args = (
                        (model.fixed + model.waiting).numpy(),
                        model.entry.sum(0)[0].numpy(),
                        obs,
                        model.error,
                    )
                    ref = sites.choice.prefix(args, h, ledger, 64)[0]
                    np.testing.assert_allclose(
                        ref[..., 1].sum(1),
                        entry["predictions"]["age_both"][g],
                        atol=1e-10,
                        rtol=0,
                    )
                    src, _, _ = checks.causes.primary(weights, deepcopy(s), blind=True)
                    cache = None if saved is None else saved["rows"][g]["packets"]
                    lookup = Replies(src, channel, folder, calls, cache, (v, g, lock))
                    if selection is None:
                        row = select(args, h, lookup, table, means)
                    else:
                        row = confirm(args, h, lookup, selection["rows"][g])
                    if cache is not None:
                        assert row["packets"] == cache
                    rows.append(row)
        assert next(states, None) is None and len(rows) == 32
    return {"version": v, "lock": lock, "channel": channel, "rows": rows}


def merge(folder):
    inputs = b.fresh.read(trial.PATH)
    docs = []
    assert digest(inputs) == b.fresh.read(trial.HELD)["observations"]
    for v, item in zip(trial.VERSIONS, inputs["entries"], strict=True):
        doc = b.fresh.read(folder / f"r{v}-sites.json.gz")
        assert doc["version"] == v and doc["lock"] == digest(item)
        docs.append(doc)
    return {"run": 1324, "source": digest(inputs), "prices": PRICES, "cohorts": docs}


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--cohort", choices=trial.VERSIONS, type=int)
    params = parser.parse_args()
    folder = params.folder
    if params.cohort:
        v = params.cohort
        item = b.fresh.read(folder / f"r{v}-predicted.json.gz")
        assert item["version"] == v and item["data"] == b.fresh.read(
            folder / f"r{v}-unlabelled.json.gz"
        )
        dest = folder / f"r{v}-sites.json.gz"
        cache = folder / "rechecks"
        cache.mkdir(exist_ok=True)
        if not dest.exists():
            data = cohort(item, folder=cache)
            b.fresh.write(dest, data)
        doc = b.fresh.read(dest)
        assert doc == cohort(item, saved=doc)
        print(
            v,
            digest(doc),
            sum(len(r["packets"]) for r in doc["rows"]),
            sum(len(r["wanted"]) for r in doc["rows"]),
        )
    else:
        doc = merge(folder)
        if not SITE.exists():
            b.fresh.write(SITE, doc)
        assert b.fresh.read(SITE) == doc
        print(digest(doc))
