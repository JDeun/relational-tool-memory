"""Infer a signed relation from isolated source states at layer 42."""

import rtm_repair_memodaydory_core as core
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_gappath_model import GapPath

MODES = ("base", "rule", "learned", "direct", "reverse", "directHard")


def features(h42):
    """Build one exchange-invariant feature row per adjacent endpoint pair."""
    if (
        not isinstance(h42, torch.Tensor)
        or h42.device.type != "cpu"
        or h42.layout != torch.strided
        or h42.dtype not in (torch.float32, torch.float64)
        or h42.ndim != 2
        or not h42.numel()
        or len(h42) % 2
        or not torch.isfinite(h42).all()
    ):
        raise ValueError("Expected finite paired CPU endpoint states")
    a, b = h42[::2], h42[1::2]
    total, distance = a + b, (a - b).abs()
    size = a.norm(dim=-1) + b.norm(dim=-1)
    if not torch.isfinite(size).all():
        raise ArithmeticError("Nonfinite pair magnitude")
    ratio = 4 * distance.norm(dim=-1) / size.clamp_min(1e-12)
    phi = torch.cat(
        (
            F.normalize(total, dim=-1, eps=1e-12),
            F.normalize(distance, dim=-1, eps=1e-12),
            ratio[:, None],
            torch.ones_like(ratio[:, None]),
        ),
        dim=-1,
    )
    if not torch.isfinite(phi).all():
        raise ArithmeticError("Nonfinite relation features")
    return phi


def _write(h42, gate):
    a, b = h42[::2], h42[1::2]
    cap = 0.05 * torch.minimum(a.norm(dim=-1), b.norm(dim=-1))
    half = (a - b) * 0.5
    clipped = half * (cap / half.norm(dim=-1).clamp_min(1e-30)).clamp_max(1)[:, None]
    first = gate[:, None] * clipped
    return torch.stack((first, -first), dim=1).flatten(0, 1)


def _adjust(scores, gate):
    pair = scores.reshape(-1, 2)
    mean = pair.mean(dim=1)
    contrast = (pair[:, 0] - pair[:, 1]) * 0.5
    moved = (1 + gate) * contrast
    adjusted = torch.stack((mean + moved, mean - moved), dim=1)
    # A zero gate must bypass even the rounding from recomputing m +/- d.
    result = torch.where(gate[:, None] == 0, pair, adjusted).flatten()
    if not torch.isfinite(result).all():
        raise ArithmeticError("Nonfinite adjusted margins")
    return result


class Recall(GapPath):
    """A single layer-42 read with either a state edit or a final margin edit."""

    _recall_request = None
    _recall_trace = None

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        if j != 42 or self._recall_request is None:
            return out
        if self._recall_trace is not None or self._marks is None:
            raise RuntimeError("Expected a single prepared layer-42 read")
        mode, weight = self._recall_request
        pos = core.positions(self._marks)[:2]
        h42 = out[pos]
        if mode == "base":
            if not torch.isfinite(h42).all():
                raise ArithmeticError("Nonfinite base endpoints")
            raw = gate = h42.new_zeros(4)
            delta = torch.zeros_like(h42)
        else:
            raw = features(h42) @ weight
            if not torch.isfinite(raw).all():
                raise ArithmeticError("Nonfinite relation prediction")
            gate = torch.where(raw.abs() >= 0.25, raw.clamp(-1, 1), 0.0)
            if mode == "reverse":
                gate = -gate
            if mode in ("learned", "reverse") and gate.any():
                delta = _write(h42, gate)
                active = gate.repeat_interleave(2) != 0
                rows, last = pos
                out[rows[active], last[active]] += delta[active]
            else:
                delta = torch.zeros_like(h42)
        self._recall_trace = h42, delta, raw, gate
        return out

    @torch.no_grad()
    def recall(self, ids, loc, weight, mode):
        """Return margins, original h42, planned edit, raw relation, soft gate
        and final margins before any scalar readout adjustment.
        """
        if (
            self._recall_request is not None
            or self._recall_trace is not None
            or self._active
            or self._marks is not None
            or self._equal_rows is not None
            or self._held is not None
            or self._agreement is not None
            or self._edit is not None
            or self._routing is not None
            or self._gap_request is not None
            or self._enabled_rows is not None
        ):
            raise RuntimeError("Reentrant relation read")
        embedding = self.w["model.embed_tokens.weight"]
        if (
            not isinstance(mode, str)
            or mode not in MODES
            or self.LAYER != 42
            or len(self.c["layer_types"]) != 52
            or self.start > 42
            or self.end > 50
            or embedding.device.type != "cpu"
            or embedding.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("Expected a 52-layer CPU backbone and relation mode")

        if mode == "rule":
            shared = (
                torch.zeros(4, dtype=torch.bool, device="cpu")
                if weight is None
                else weight
            )
            scores, delta, diag, h42 = self.equal(ids, loc, "plain", None, shared)
            gate = diag[::2, 1]
            return scores, h42, delta, gate, gate, scores
        if mode == "base":
            if weight is not None:
                raise ValueError("Base mode takes no weight")
        elif (
            not isinstance(weight, torch.Tensor)
            or weight.layout != torch.strided
            or weight.device.type != "cpu"
            or weight.dtype != embedding.dtype
            or weight.shape != (2 * embedding.shape[1] + 2,)
            or not torch.isfinite(weight).all()
        ):
            raise ValueError("Expected a finite relation vector matching the backbone")

        try:
            self._recall_request = mode, weight
            unadjusted, _, _ = self.isolate(ids, loc, "base")
            if self._recall_trace is None:
                raise RuntimeError("Missing layer-42 read")
            h42, delta, raw, gate = self._recall_trace
            scores = unadjusted
            if mode in ("direct", "directHard"):
                scores = _adjust(
                    unadjusted, gate.sign() if mode == "directHard" else gate
                )
            return scores, h42, delta, raw, gate, unadjusted
        finally:
            self._recall_request = self._recall_trace = None
