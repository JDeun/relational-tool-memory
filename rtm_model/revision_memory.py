"""Frozen parser relationship weights and signed-revision conditioning."""

from hashlib import sha256
from itertools import permutations

from safetensors.torch import load
import torch

from .memory import CAPABILITIES, FEATURES


ARMS = ("expandedSymmetricReadout", "sameHistoryDirect", "inferredDirect")
PROFILES = 4
MASK_COUNT = 1 << PROFILES
TRANSFORMS = tuple((order, flip) for order in permutations(range(PROFILES)) for flip in (0, MASK_COUNT - 1))
GROUP = len(TRANSFORMS) + 1
HYPOTHESES = 2 * GROUP + 1
CONTAMINATION = .005
MINIMUM_PAIRS = 8
MINIMUM_CONFIDENCE = .85
MASKS = torch.arange(MASK_COUNT)
PARENT = torch.tensor([0] * GROUP + [GROUP] * GROUP + [2 * GROUP])
DIFFUSE = torch.tensor([GROUP - 1] * GROUP + [2 * GROUP - 1] * GROUP + [2 * GROUP])
TRANSFORMED = torch.tensor([[sum(((mask >> point) & 1) << i for i, point in enumerate(order)) ^ flip
                             for order, flip in TRANSFORMS] for mask in range(MASK_COUNT)])
INDEPENDENT = torch.arange(HYPOTHESES) == DIFFUSE
ADDRESSES = torch.tensor([[sum(((mask >> i) & 1) << point for i, point in enumerate(
    (target, *(p for p in range(PROFILES) if p != target)))) for mask in range(MASK_COUNT)] for target in range(PROFILES)])


class RevisionWeights:
    def __init__(self, models, prior, digest):
        if (models.shape != (len(ARMS), 2, HYPOTHESES, MASK_COUNT, MASK_COUNT) or prior.shape != (HYPOTHESES,)
                or models.dtype != torch.float64 or prior.dtype != torch.float64
                or not torch.isfinite(models).all() or not torch.isfinite(prior).all()
                or not (models > 0).all() or not (prior > 0).all()
                or (models.sum(-1) - 1).abs().max() > 1e-10 or abs(float(prior.sum()) - 1) > 1e-10):
            raise ValueError("Invalid frozen paired-revision probability tables.")
        self.models, self.prior, self.digest = models, prior, digest

    @classmethod
    def load(cls, path):
        raw = path.read_bytes()
        fields = load(raw)
        if fields.keys() != {"models", "prior"}:
            raise ValueError("Invalid paired-revision weight fields.")
        return cls(fields["models"], fields["prior"], sha256(raw).hexdigest())

    @torch.inference_mode()
    def posterior(self, evidence):
        log_weights = self.prior.log().repeat(len(ARMS), 1)
        for gate, before, after in evidence:
            for route in range(2):
                values = self.models[:, route, :, gate]
                old = values[:, PARENT, before[route]]
                diffuse = values[:, DIFFUSE, after[route]]
                match = torch.cat((TRANSFORMED[before[route]] == after[route], torch.tensor([False])))
                match = torch.cat((match, match, torch.tensor([False])))
                chance = torch.where(INDEPENDENT, diffuse, (1 - CONTAMINATION) * match.double() + CONTAMINATION * diffuse)
                log_weights += (old * chance).log()
        return log_weights.softmax(-1)

    @torch.inference_mode()
    def relations(self, posterior, gate, route, target, states):
        known, seen = states[route]
        remote_known, remote_seen = states[1 - route]
        own = self.models[:, route, :, gate] * ((MASKS & known) == seen)
        remote = self.models[:, 1 - route, :, gate][..., (MASKS & remote_known) == remote_seen].sum(-1)
        masses = (own * (posterior * remote).unsqueeze(-1)).sum(-2)
        return (masses / masses.sum(-1, keepdim=True))[:, ADDRESSES[target]]

    def forecast(self, reader, evidence, gate, route, target, states):
        if len(evidence) < MINIMUM_PAIRS:
            return None
        posterior = self.posterior(evidence)
        if (posterior.amax(-1) < MINIMUM_CONFIDENCE).any():
            return None
        learned, reference, structural = self.relations(posterior, gate, route, target, states)
        query = [0.] * FEATURES
        query[CAPABILITIES:CAPABILITIES + 2] = (float(route), float(target % 2))
        return {"learned": reader.decode_joint_hypothesis_forecast(tuple(query), tuple(learned.tolist())),
                "reference": float(reference[1::2].sum()), "structural": float(structural[1::2].sum())}
