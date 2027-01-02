"""SWIVEL: learn how to combine two commands before the last frozen layers.

Small random WAKE blocks only. Each background has four paired variants.
The simulator creates paired calibration events, but no true configuration
is input to an inference network. The only training targets are tool outputs.
"""

import json
from dataclasses import dataclass
from itertools import product

import rtm_repair_memodaydory_bridle as br
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_swivel_direct import endpoint
from rtm_repair_memodaydory_swivel_grade import grade
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(995101, 995109)
DTYPE = torch.float64
TOL = 1e-9
MODES = ("internal", "direct2", "output4", "raw", "posterior")
INPUTS = tuple(product((0, 1), repeat=2))


def coefficients(tables):
    """Rows of reconstructed truth tables, mapped to signed multilinear form."""
    f = torch.as_tensor(tables, dtype=DTYPE)
    if f.ndim != 2 or f.shape[1] != 4 or not ((f == 0) | (f == 1)).all():
        raise ValueError("Expected four binary measurements per relation")
    basis = f.new_tensor([[1, -1, -1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, 1, 1, 1]])
    return (2 * f - 1) @ basis / 4


def recovered():
    tables = []
    drifts = []
    for rule in br.KNOWN:
        grouped = [
            br.estimate(rule, s, d, e) for s, d, e in product((0, 1), (1, 6), (0, 1))
        ]
        if len({r[0] for r in grouped}) != 1:
            raise ArithmeticError("Ambiguous relation")
        tables.append(grouped[0][0])
        for (s, d, e), (_, fitted, rate) in zip(
            product((0, 1), (1, 6), (0, 1)), grouped, strict=True
        ):
            if s != fitted or 16 * rate != d:
                raise ArithmeticError("Bad sign or drift calibration")
        drifts.append(tuple(int(16 * row[2]) for row in grouped[::2][:2]))
    if len(set(drifts)) != 1:
        raise ArithmeticError("Mismatched request policy")
    # Equal weight for opposite conventions. The intervention always applies
    # the fitted sign after the binary decision, leaving correctness unchanged.
    return coefficients(tables), list(drifts[0])


def commands(generator, n):
    x = 0.15 * torch.randn(n, 2, 4, 8, dtype=DTYPE, generator=generator)
    x = x[:, None].repeat(1, 4, 1, 1, 1)
    polarity = 2 * torch.randint(2, (n, 1, 2), generator=generator) - 1
    sign = 2 * x.new_tensor(INPUTS) - 1
    x[:, :, :, 1, 0] += 0.25 * polarity * sign
    x[:, :, :, 2, 1] += 0.25 * polarity
    return x


@torch.no_grad()
def states(net, x):
    """Never merge a pair of commands before the adapter."""
    n = len(x)
    h = x.reshape(-1, 4, 8)
    mark = net.w["model.embed_tokens.weight"][0].view(1, 1, 8)
    result = {}
    for layer in range(-1, 5):
        if layer >= 0:
            h = net.layer(h, layer)
            mark = net.layer(mark, layer)
        if layer in (-1, 2, 4):
            result[layer] = (h[:, 1:3].reshape(n, 4, 2, 2, 8), mark[0, 0])
    return result


def combine(u, v, coef):
    """Use the observed mode, not the simulator's identity."""
    # Question layout: [background, relation, command, channel].
    a, b, c, d = coef.T[:, :, None, None]
    return a + b * u[:, None] + c * v[:, None] + d * (u * v)[:, None]


@dataclass
class Readout:
    score: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor


class Adapter(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        rng = torch.Generator().manual_seed(seed + 200000)

        def param(*shape):
            return torch.nn.Parameter(
                0.2 * torch.randn(*shape, dtype=DTYPE, generator=rng)
            )

        self.left = param(8, 4)
        self.right = param(8, 4)
        self.up = param(4, 8)
        self.head = param(8)
        self.bias = torch.nn.Parameter(torch.zeros((), dtype=DTYPE))

    def slots(self, features):
        a = features[..., 0, :] @ self.left
        b = features[..., 1, :] @ self.right
        return torch.tanh(a * b).unbind(dim=2)

    def read(self, net, state, coef, *, internal=False, reduced=False):
        x, mark = state
        u, v = self.slots(x)
        g = combine(u, v, coef)
        marker = mark + g @ self.up
        h = marker.reshape(-1, 1, 8)
        if reduced:
            h = endpoint(net, h)
        elif internal:
            h = net.layer(net.layer(h, 3), 4)
        final = h.reshape_as(marker)
        return Readout(final @ self.head + self.bias, marker, final)

    def posterior(self, state, coef):
        x, mark = state
        u, v = self.slots(x)

        # Mean of each signed bit from its sigmoid probability. No label for
        # either slot is provided separately to the optimizer.
        def mean(t):
            return torch.tanh(((mark + t @ self.up) @ self.head + self.bias) / 2)

        signed = combine(mean(u)[..., None], mean(v)[..., None], coef).squeeze(-1)
        return ((signed + 1) / 2).clamp(1e-12, 1 - 1e-12)


def fit(net, train, coef, seed, arm):
    model = Adapter(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    target = torch.tensor(br.KNOWN, dtype=DTYPE)[None].expand(len(train[0]), -1, -1)
    for _ in range(96):
        optimizer.zero_grad(set_to_none=True)
        if arm == "posterior":
            loss = F.binary_cross_entropy(model.posterior(train, coef), target)
        else:
            logits = model.read(net, train, coef, internal=arm == "internal").score
            loss = F.binary_cross_entropy_with_logits(logits, target)
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite training objective")
        loss.backward()
        optimizer.step()
    return model.eval()


def decisions(scores):
    if not torch.isfinite(scores).all():
        raise ArithmeticError("Nonfinite prediction")
    return (scores > 0).long()


def retain(bits, coef):
    # A and B choices use only predictions on the same input. The retained
    # predictions are outputs of two reads; this is not a single-read route.
    u, v = (2 * bits[:, :2] - 1).to(DTYPE).unbind(dim=1)
    return decisions(combine(u[..., None], v[..., None], coef).squeeze(-1))


def compare(a, b):
    return all(
        torch.equal(x.contiguous().view(torch.int64), y.contiguous().view(torch.int64))
        for x, y in zip(
            (a.before, a.after, a.score), (b.before, b.after, b.score), strict=True
        )
    )


@torch.no_grad()
def replay(model, net, x):
    # Only a previously missing fourth calibration command is added.
    base = br.intervene(br.OR, 0, 6, 1, (0, 1, 2))
    event = br.intervene(br.OR, 0, 6, 1, (3,))
    other = br.intervene(br.B, 0, 1, 0, (0, 1, 2, 3))

    def apply(log):
        edited = br.infer(log, br.calibrate(1))
        neighbor = br.infer(other, br.calibrate(0))
        params = coefficients((edited.table, neighbor.table))
        return model.read(net, x, params, internal=True)

    full = base + event
    old, new = apply(base), apply(full)

    def subset(t):
        return Readout(t.score[:, 1], t.before[:, 1], t.after[:, 1])

    undo = full[: -len(event)]
    if not (
        compare(old, apply(undo))
        and compare(new, apply(undo + event))
        and compare(subset(old), subset(new))
    ):
        raise ArithmeticError("Edited state did not replay")
    before, after = [decisions(t.score[:, 0]) for t in (old, new)]
    goal = torch.tensor(br.OR)[None]
    fixed, lost = (before != goal) & (after == goal), (before == goal) & (after != goal)
    return {
        "rows": before.numel(),
        "priorHits": int((before == goal).sum()),
        "revisedHits": int((after == goal).sum()),
        "fixed": int(fixed.sum()),
        "lost": int(lost.sum()),
        "fixed11": int(fixed[:, 3].sum()),
        "lost11": int(lost[:, 3].sum()),
        "unaffectedInputDecisionChanges": int((before[:, :3] != after[:, :3]).sum()),
        "editedStates": int(
            ((old.after[:, 0] - new.after[:, 0]).abs().amax(-1) > TOL).sum()
        ),
        "replayAndNeighborVerified": 1,
    }


def trial(seed, coef):
    cfg, w, _ = fixture(seed)
    net = Dory(cfg, w, recurrent)
    g = torch.Generator().manual_seed(seed + 100000)
    train = states(net, commands(g, 32))
    levels = {"raw": -1, "internal": 2, "posterior": 2, "direct2": 2, "output4": 4}
    models = {k: fit(net, train[levels[k]], coef, seed, k) for k in MODES}
    test = states(net, commands(g, 64))
    with torch.no_grad():
        main = models["internal"]
        read = main.read(net, test[2], coef, internal=True)
        compressed = main.read(net, test[2], coef, reduced=True)
        out = {
            "internal": decisions(read.score),
            "contraction": decisions(compressed.score),
        }
        for k in ("direct2", "output4", "raw"):
            out[k] = decisions(models[k].read(net, test[levels[k]], coef).score)
        out["posterior"] = decisions(models["posterior"].posterior(test[2], coef) - 0.5)
        out["hardPosterior"] = retain(out["posterior"], coef)
        out["both"] = retain(out["internal"], coef)
        out["removed"] = decisions(
            main.read(net, test[2], coef.mean(0, keepdim=True), internal=True).score
        ).expand_as(out["internal"])
        out["wrong"] = decisions(
            main.read(net, test[2], coef[[1, 0, 3, 2]], internal=True).score
        )
        proof = {
            "maxMarkerError": float((compressed.after - read.after).abs().max()),
            "maxScoreError": float((compressed.score - read.score).abs().max()),
            "differentDecisions": int((out["internal"] != out["contraction"]).sum()),
        }
        restored = replay(main, net, test[2])
        return {k: v.tolist() for k, v in out.items()}, proof, restored


def report():
    coef, estimates = recovered()
    data = {}
    results = {}
    for seed in SEEDS:
        arms, proof, restore = trial(seed, coef)
        summary = grade(arms, estimates)
        for k, v in arms.items():
            data.setdefault(k, []).extend(v)
        results[str(seed)] = {
            "hits": {k: v["hits"] for k, v in summary["arms"].items()},
            "comparison": summary["comparisons"],
            "contraction": proof,
            "correction": restore,
        }
    overall = grade(data, estimates)
    comparisons = overall["comparisons"]
    passed = {
        k: all(
            v[metric] > 0
            for metric in (
                "delta",
                "worstLeaveOneOut",
                "perfectDelta",
                "bothCorrectDelta",
            )
        )
        for k, v in comparisons.items()
    }
    contraction = all(max(r["contraction"].values()) <= TOL for r in results.values())
    return {
        "seeds": results,
        "overall": overall,
        "correction": {
            k: sum(r["correction"][k] for r in results.values()) for k in restore
        },
        "passes": passed,
        "exactContraction": contraction,
        "candidate": all(passed.values()) and not contraction,
        "note": "Pooled groups are distinct synthetic backgrounds. Model seeds and related questions are not independent trials of generalization.",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
