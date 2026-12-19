"""Separate real changes from a temporary fault in the observation channel."""

import argparse
from pathlib import Path

import rtm_budget_allocation as allocation
import rtm_budget_trial as budget
import rtm_product_revision_prospective as trial
import torch

from rtm_model.revision_evidence import digest

trust = budget.budget.dr.trust


class Filter:
    """A is the retained rule. B explains current probes in either transient state."""

    def __init__(self, first, prior, fault_share=0.5):
        assert 0 <= fault_share <= 1
        self.fixed = 0.75 * first
        self.waiting = 0.25 * first
        self.active = first.new_zeros(2, 4, len(first), len(prior))
        self.entry = first.new_tensor([1 - fault_share, fault_share])[:, None, None] * prior
        self.normalizer = first.new_tensor(1.0)

    def observe(self, table, base):
        # Rows are rules. Columns are the 16 possible masks, with target in bit zero.
        evidence = table.sum(1)
        self.shared = (self.fixed + self.waiting + self.active[0].sum((0, 1))) @ table
        self.fixed = self.fixed * evidence
        self.waiting = self.waiting * evidence
        self.active = self.active * evidence
        self.base = base
        self.fault = self.active[1].sum((0, 2)) @ base
        mass = self.shared + self.fault
        return mass / mass.sum()

    def finish(self, point, reported, confirmed):
        if confirmed is not None:
            assert confirmed in (0, 1) and reported in (0, 1)
            keep = ((torch.arange(16) >> point) & 1) == confirmed
            if confirmed != reported:
                self.fixed.zero_()
                self.waiting.zero_()
                self.active[0].zero_()
                self.shared.zero_()
            self.active[1] *= self.base[:, keep].sum(1)[None, :, None]
            self.fault = self.fault * keep
        mass = self.shared + self.fault
        z = mass.sum()
        assert z > 0
        fault = self.fault.sum() / z
        changed = self.active[0].sum() / z
        self.normalizer = z
        # Each transient branch carries A forward. B observations never overwrite A.
        self.fixed = (self.fixed + 0.25 * self.active[:, -1].sum((0, 2))) / z
        birth = self.entry * self.waiting[:, None] / 32
        self.active = (0.75 * self.active + torch.cat([birth[:, None], 0.25 * self.active[:, :-1]], dim=1)) / z
        self.waiting = (31 / 32) * self.waiting / z
        return mass / z, float(fault), float(changed)


def value(mass, point):
    bit = (torch.arange(16) & (1 << point)) != 0
    p, q = mass[bit].sum(), mass[~bit].sum()
    if min(p, q) <= 0:
        return 0.0
    diff = mass[bit][1::2].sum() / p - mass[~bit][1::2].sum() / q
    return float(p * q * diff.square())


def primary(weights, scope, call=None, *, blind=False):
    source = budget.Inspections(scope, call)
    history = trial.calibration_masks(scope["meta"], scope["events"], scope["split"], scope["group"])
    assert len(history) == 1
    first = weights.prior if blind else weights.posterior(history)[0]
    table, _ = trust.observations(weights, source.surveys)
    base, _ = trust.observations(weights, [(g, r, t, ((0, 0), (0, 0))) for g, r, t, _ in source.surveys])
    points = [
        1 + [x for x in range(4) if x != t].index(source.requests[i][2])
        for i, (_, _, t, _) in enumerate(source.surveys)
    ]
    public = (weights.prior, first, table, points)
    pred, choices, _ = budget.budget.play(public, source, "gain", budget.THRESHOLDS, costs=budget.costs()["gain"])
    rows = []
    for i, selected in enumerate(choices):
        raw = source.visible.get(i)
        assert selected == (raw is not None)
        obs = table[i]
        if selected:
            obs = obs * (((torch.arange(16) >> points[i]) & 1) == raw)
        rows.append((obs, base[i], points[i], raw))
    assert len(source.visible) == 32
    return source, (first, weights.prior, rows), pred


def replay(inputs, mode="none", *, lookup=None, costs=None, random_set=None, share=0.5):
    first, prior, rows = inputs
    state = Filter(first, prior, share)
    decisions = {}
    utilities = []
    records = []
    n, k = 32, 8
    for i, (table, base, point, reported) in enumerate(rows):
        mass = state.observe(table, base)
        confirmation = None
        if reported is not None:
            gain = value(mass, point)
            utilities.append(gain)
            if mode == "random":
                buy = (32 - n) in random_set
            elif mode in ("select", "repeat"):
                buy = k == n or (k > 0 and gain >= costs[n, k])
            else:
                assert mode == "none"
                buy = False
            if buy:
                response = lookup(i)
                decisions[i] = response
                if mode == "repeat":
                    assert response == reported
                else:
                    confirmation = response
                k -= 1
            n -= 1
        records.append(state.finish(point, reported, confirmation))
    assert n == 0 and k == (8 if mode == "none" else 0)
    return records, decisions, utilities


def recalibrate(weights):
    archive = budget.fresh.read(Path("research/results/rtm-autoresearch-729-budget-evidence.json.gz"))
    assert digest(archive["sealed"]) == archive["seal"]
    data = archive["sealed"]["data"]
    values = []
    for pair, run in enumerate(budget.DYNAMIC):
        trial.select_fixture(run)
        for idx, scope in enumerate(data["groups"][str(run)]):
            source, inputs, direct = primary(weights, scope)
            start = pair * 1024 + idx * 64
            reference = data["cases"][start : start + 64]
            assert set(source.visible) == {i for i, c in enumerate(reference) if c["selected"]["gain"]}
            torch.testing.assert_close(
                direct, torch.tensor([c["direct"]["gain"] for c in reference], dtype=torch.float64), rtol=0, atol=1e-12
            )
            original, _, _ = replay(inputs, share=0)
            reconstructed = torch.stack([row[0][1::2].sum() for row in original])
            torch.testing.assert_close(reconstructed, direct, rtol=0, atol=1e-12)
            values.extend(replay(inputs)[2])
    assert len(values) == 1024
    plan, _ = allocation.plan(values, 32, 8)
    return {
        "run": 735,
        "source": archive["seal"],
        "eligible": len(values),
        "firstCost": plan[32, 8],
        "costs": [[n, k, v] for (n, k), v in plan.items()],
    }


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--output", type=Path, required=True)
    path = args.parse_args().output
    torch.set_num_threads(1)
    result = recalibrate(budget.decoder.RevisionWeights.load(budget.decoder.plan.WEIGHTS))
    budget.fresh.write(path, result)
    budget.decoder.print_report(
        {k: v for k, v in result.items() if k != "costs"} | {"sha256": budget.decoder.sha256_file(path)}
    )
