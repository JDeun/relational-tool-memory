"""SEQUOIA. Repair one aliased reference and invalidate dependent tool calls."""

import json
import sys
from fractions import Fraction
from pathlib import Path
from random import Random

import rtm_repair_memodaydory_ash as ash
import rtm_repair_memodaydory_cypress as cy
import rtm_repair_memodaydory_elm as elm
import rtm_repair_memodaydory_fir as fir
import rtm_repair_memodaydory_maple as maple
import torch
import torch.nn.functional as F

DT = ash.DT
SEEDS = (1745501, 1745502, 1745503)


def sample(device, seed, n):
    rng = Random(seed)
    hardware = maple.wiring(device["seed"])
    controls = []
    tests = []
    for i in range(n):
        threshold = 1 if i % 2 == 0 else 3

        def draw(k=threshold):
            r = 1 if rng.randrange(4) < k else -1
            return maple.sample(
                rng, hardware, r, rng.choice(maple.SIGNS), rng.choice(maple.SIGNS)
            )

        controls.append([draw()[3 + device["port"]] for _ in range(15)])
        tests.append(draw())
    return torch.tensor(controls, dtype=DT), torch.tensor(tests, dtype=DT)


def estimate(controls, rates):
    return torch.tensor(
        [float(fir.fraction(rates, k, 15)) for k in (controls > 0).sum(1).tolist()],
        dtype=DT,
    )


def initial_step(stack, w):
    n = len(w)
    fresh = ash.initial(stack, n)
    return cy.step(stack, (fresh, fresh), torch.full((n,), 4), w)


class Bank:
    def __init__(self, stack, params, controls, raw, rates):
        self.stack = stack
        self.params = params
        self.raw = raw
        self.visible = F.pad(raw[:, :3], (0, 4))
        self.rates = rates
        self.original = controls.clone()
        self.current = controls.clone()
        self.alias = {15: 0}
        self.prior = estimate(self.current, rates)
        self.write = elm.encode(params, self.visible, self.prior)
        self.h, self.state = initial_step(stack, self.write)

    def change(self, alias):
        idx = self.alias[alias]
        self.current[:, idx].neg_()
        self.prior = estimate(self.current, self.rates)
        new = elm.encode(self.params, self.visible, self.prior)
        # At the first token both paths have the same past. The common affine
        # update cancels; only the three affected heads are modified in place.
        h, (clean, dirty) = initial_step(self.stack, new - self.write)
        delta = dirty[-1].state - clean[-1].state
        self.state[1][-1].state[:, :3].add_(delta[:, :3])
        self.h.add_(h)
        self.write = new

    def snapshot(self):
        return tuple(
            v.clone()
            for v in (
                self.current,
                self.prior,
                self.write,
                self.h,
                self.state[1][-1].state,
            )
        )

    def trace(self):
        # Start with the corrected state. Never reuse an old path's observations.
        idx = torch.arange(len(self.raw))
        visible = self.visible
        h, caches = self.h, self.state
        trace = torch.zeros(len(idx), 3, 3, dtype=torch.long)
        outputs = torch.zeros(len(idx), 3, 9, dtype=DT)
        width = sum(v[0].numel() for path in caches for c in path for v in c)
        memory = torch.zeros(len(idx), 3, width, dtype=DT)
        for depth in range(3):
            logits = h @ self.params[-2] + self.params[-1]
            act, answer = ash.decisions(logits, visible, depth)
            trace[idx, depth, 0] = act
            trace[idx, depth, 1] = torch.where(act == 0, answer + 1, 0)
            outputs[idx, depth] = logits
            memory[idx, depth] = torch.cat(
                [v.flatten(1) for path in caches for c in path for v in c], 1
            )
            mask = act != 0
            if not mask.any():
                break
            idx = idx[mask]
            selected = act[mask]
            observed = self.raw[idx, selected + 2]
            trace[idx, depth, 2] = observed.long()
            visible, tokens = ash.reveal(visible[mask], selected, observed)
            write = elm.encode(self.params, visible, self.prior[idx])
            h, caches = cy.step(
                self.stack, tuple(ash.select(c, mask) for c in caches), tokens, write
            )
        return trace, outputs, memory


def changes(left, right):
    a, b = left[0], right[0]
    return {
        "first": int((a[:, 0, 0] != b[:, 0, 0]).sum()),
        "actions": int((a[:, :, 0] != b[:, :, 0]).any(1).sum()),
        "answer": int((a[:, :, 1].sum(1) != b[:, :, 1].sum(1)).sum()),
    }


def verify(left, right):
    d = ash.compare(left, right)
    if d["different"] or not all(x <= 1e-9 for x in d.values()):
        raise ArithmeticError("restoration failed")
    return d


def check(bank, other):
    before = other.snapshot()
    original = bank.trace()
    previous = original
    pointer = bank.state[1][-1].state.data_ptr()
    corrected = None
    reports = []
    for action in ("correct", "undo", "redo"):
        bank.change(15)
        current = bank.trace()
        expected = bank.original.clone()
        if action != "undo":
            expected[:, 0].neg_()
        rebuilt = Bank(bank.stack, bank.params, expected, bank.raw, bank.rates)
        if (
            not torch.equal(bank.current, expected)
            or pointer != bank.state[1][-1].state.data_ptr()
        ):
            raise ArithmeticError("incorrect original or replaced matrix")
        if not all(
            torch.equal(x, y) for x, y in zip(before, other.snapshot(), strict=True)
        ):
            raise ArithmeticError("changed unrelated device")
        if corrected is None:
            corrected = current
        reports.append(
            {
                "stage": action,
                "full": verify(current, rebuilt.trace()),
                "restored": verify(
                    current, original if action == "undo" else corrected
                ),
                "changed": changes(previous, current),
            }
        )
        previous = current
    return reports


@torch.no_grad()
def run(devices, models):
    banks = []
    for device, model, seed in zip(devices, models, SEEDS, strict=True):
        if device["seed"] != model["device"]:
            raise ValueError("device mismatch")
        rates = tuple(map(Fraction, device["rates"][device["port"]]))
        params = [
            torch.tensor(v, dtype=DT) for v in model["models"]["matrix"]["params"]
        ]
        controls, raw = sample(device, seed, 128)
        controls[:, 0].neg_()
        banks.append(Bank(ash.t.make(model["seed"]), params, controls, raw, rates))
    return [
        {
            "device": devices[i]["seed"],
            "seed": SEEDS[i],
            "rows": len(bank.raw),
            "other": devices[(i + 1) % 3]["seed"],
            "stages": check(bank, banks[(i + 1) % 3]),
        }
        for i, bank in enumerate(banks)
    ]


if __name__ == "__main__":
    ash.t.setup()
    print(
        json.dumps(
            run(*[json.loads(Path(p).read_text()) for p in sys.argv[1:]]),
            sort_keys=True,
            allow_nan=False,
        )
    )
