"""ASTATINE. Edit only the writes downstream of a corrected calibration source."""

import json

import rtm_repair_memodaydory_bromine as br
import torch

DT = torch.float64
ROUTE = (0, 0, 1, 1, 2, 2, 3)
AFFECTED = ((1, 3, 5), (1, 2, 4))
RATES = (br.P_RATE, br.C_RATE)
TOL = 1e-10


def writes(x, w):
    v = x[:, :, None] * w[None]
    return torch.stack(
        (v[:, 0] + v[:, 1], v[:, 2] + v[:, 3], v[:, 4] + v[:, 5], v[:, 6]), 1
    )


class Ledger:
    """A column is an original ID. Creating a reference adds no evidence."""

    def __init__(self, obs, old, m, w):
        if (
            w.shape != (7, 6)
            or w.dtype != DT
            or obs.device != w.device
            or not bool((obs.abs() == 1).all())
        ):
            raise ValueError("expected sign observations and [7,6] FP64 weights")
        self.start = old + 2
        self.m = m
        self.w = w.detach().clone()
        self.original = obs.detach().clone()
        self.obs = self.original.clone()
        self.aliases = {}
        self.history = []
        self.future = []
        n, p, c, pz, pr, cz, cr, x, y, j = br.parts(self.obs, old, m)
        self.h, self.d, self.k = (v[:, 0] for v in br.past(n, p, c))
        self.u, self.v, self.t = x.sum(1) * 0.4, y[:, 0] * 0.75, j[:, 0] * 0.75
        self.sums = torch.stack(((pz * pr).sum(1), (cz * cr).sum(1)), 1)
        self.rates = torch.stack(
            [br.calibrated(self.sums[:, i], RATES[i]) for i in (0, 1)], 1
        )
        self.terms = br.features(self.obs, old, m)
        self.delta = writes(self.terms, self.w)

    def _updates(self, src):
        a, b = self.rates.unbind(1)
        joint = self.v * self.t * (self.k * a * b)
        if src == 0:
            h = self.h * a
            return joint, self.u * self.t * h, h
        d = self.d * b
        return joint, self.v * self.t * d, self.u * self.v * d

    def _id(self, column):
        if not isinstance(column, int):
            raise TypeError("use an integer column ID")
        if 0 <= column < self.obs.shape[1]:
            return column
        if column in self.aliases:
            return self.aliases[column]
        raise IndexError("unregistered column")

    def copy(self, column):
        idx = self._id(column)
        alias = self.obs.shape[1] + len(self.aliases)
        self.aliases[alias] = idx
        return alias

    def resolve(self, alias):
        return self.obs[:, self._id(alias)].clone()

    def _toggle(self, column):
        group = (column - self.start) // self.m
        src = group // 2
        partner = column + (self.m if group % 2 == 0 else -self.m)
        self.sums[:, src].add_(self.obs[:, column] * self.obs[:, partner], alpha=-2)
        self.obs[:, column].neg_()
        self.rates[:, src].copy_(br.calibrated(self.sums[:, src], RATES[src]))
        for idx, new in zip(AFFECTED[src], self._updates(src), strict=True):
            increment = (new - self.terms[:, idx])[:, None] * self.w[idx]
            self.delta[:, ROUTE[idx]].add_(increment)
            self.terms[:, idx].copy_(new)

    def flip(self, column):
        idx = self._id(column)
        if not self.start <= idx < self.start + 4 * self.m:
            raise ValueError("edits support only calibration Z and R columns")
        self._toggle(idx)
        self.history.append(idx)
        self.future.clear()

    def undo(self):
        if not self.history:
            raise IndexError("no edit to undo")
        idx = self.history.pop()
        self._toggle(idx)
        self.future.append(idx)

    def redo(self):
        if not self.future:
            raise IndexError("no edit to redo")
        idx = self.future.pop()
        self._toggle(idx)
        self.history.append(idx)


def difference(a, b):
    err = float((a - b).abs().max())
    if not err <= TOL:
        raise ArithmeticError("full replay differs from partial update")
    return err


@torch.no_grad()
def audit(seed=1734201):
    old, m, n = 3, 3, 64
    obs, _, _ = br.generate(seed, n, old, m)
    w = torch.randn(7, 6, dtype=DT, generator=torch.Generator().manual_seed(seed + 1))
    ledger = Ledger(obs, old, m, w)
    baseline = ledger.delta.clone()
    pointer = ledger.delta.data_ptr()
    records = []
    for col in range(ledger.start, ledger.start + 4 * m):
        alias = ledger.copy(col)
        src = (col - ledger.start) // (2 * m)
        untouched = ledger.sums[:, 1 - src].clone()
        keep = [i for i in range(7) if i not in AFFECTED[src]]
        other = ledger.terms[:, keep].clone()
        edited = None
        stages = []
        for label in ("flip", "undo", "redo", "undo"):
            if label == "flip":
                ledger.flip(col)
                edited = ledger.delta.clone()
            else:
                getattr(ledger, label)()
            ref = obs.clone()
            if label != "undo":
                ref[:, col].neg_()
            if not (
                torch.equal(ledger.obs, ref)
                and torch.equal(ledger.original, obs)
                and torch.equal(ledger.resolve(alias), ref[:, col])
                and ledger.delta.data_ptr() == pointer
                and torch.equal(ledger.sums[:, 1 - src], untouched)
                and torch.equal(ledger.terms[:, keep], other)
                and torch.equal(ledger.delta[:, 3], baseline[:, 3])
            ):
                raise ArithmeticError(
                    "source, alias, storage, or independent component changed"
                )
            full = br.features(ref, old, m)
            stages.append(
                {
                    "action": label,
                    "terms_error": difference(ledger.terms, full),
                    "write_error": difference(ledger.delta, writes(full, w)),
                    "replay_error": difference(
                        ledger.delta, baseline if label == "undo" else edited
                    ),
                    "changed": ((ledger.delta - baseline).abs().amax(2) > TOL)
                    .sum(0)
                    .tolist(),
                }
            )
        records.append(
            {
                "column": col,
                "alias": alias,
                "source": "PC"[src],
                "terms": AFFECTED[src],
                "stages": stages,
            }
        )
    return {
        "seed": seed,
        "weight_seed": seed + 1,
        "n": n,
        "old": old,
        "m": m,
        "tol": TOL,
        "records": records,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))
