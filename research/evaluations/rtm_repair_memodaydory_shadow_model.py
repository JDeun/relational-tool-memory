"""Post-write exits and a mathematically matched read without changing the state."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_row_model import PackedLast
from rtm_repair_memodaydory_shadow_scalar import projected

MODES = (
    "learned",
    "scalar",
    "average",
    "proxy",
    "plain",
    "reverse",
    "erase",
    "restored",
)
DIRECT = ("scalar", "average", "proxy")


def route(score, raw):
    if (
        score.shape != (8,)
        or raw.shape != (4,)
        or not torch.isfinite(score).all()
        or not torch.isfinite(raw).all()
    ):
        raise ValueError("Invalid paired read")
    immediate = score.abs() >= 0.25
    peer = torch.arange(8) ^ 1
    rel = raw.repeat_interleave(2)
    sent = (~immediate) & immediate[peer] & (rel.abs() >= 0.25)
    return torch.where(sent, (score[peer] > 0) ^ (rel > 0), score > 0), immediate, sent


class Shadow(PackedLast):
    _watch = False
    _post = None

    def layer(self, x, j, cond=None):
        result = super().layer(x, j, cond)
        if self._watch and j == 42:
            if self._post is not None:
                raise RuntimeError("Repeated intervention")
            self._post = result[torch.arange(8), self._marks[:, 0]]
        return result

    @torch.no_grad()
    def compare(self, ids, loc, heads, mode):
        if (
            mode not in MODES
            or any(
                t is not None
                for t in (
                    self._post,
                    self._writer_request,
                    self._writer_trace,
                    self._bridge_request,
                    self._bridge_trace,
                    self._recall_request,
                    self._recall_trace,
                    self._marks,
                )
            )
            or self._active
            or self._watch
        ):
            raise ValueError("Expected one independent shadow request")
        relation, theta, vector, direct, mean = heads
        ref = self.w["model.embed_tokens.weight"]
        d = ref.shape[1]
        if (
            torch.is_autocast_enabled("cpu")
            or any(
                t.shape != shape
                or t.dtype != ref.dtype
                or t.device.type != "cpu"
                or not torch.isfinite(t).all()
                for t, shape in zip(
                    heads, ((2 * d + 2,), (d + 1,), (d,), (d,), ()), strict=True
                )
            )
            or abs(float(vector.double().norm()) - 1) > 1e-5
        ):
            raise ValueError("Invalid heads")
        writing = (
            "learned"
            if mode in ("learned", "restored", "erase")
            else "reverse"
            if mode == "reverse"
            else "plain"
        )
        weight = torch.zeros_like(relation) if mode == "erase" else relation
        log = {}

        def select(h):
            delta, original, a, _, unit = self._writer_trace
            _, _, raw, gate = self._recall_trace
            if mode in DIRECT:
                score = projected(h, a, vector, theta)
            else:
                score = (
                    F.normalize(self._post, dim=1, eps=1e-12) @ theta[:-1] + theta[-1]
                )
            bits, strong, sent = route(score, raw)
            change = torch.zeros_like(score)
            if mode == "average":
                change = a * mean
            if mode == "proxy":
                change = a * (unit @ direct)
            log.update(
                h=h,
                post=self._post,
                delta=delta,
                pre=original,
                amplitude=a,
                raw=raw,
                gate=gate,
                score=score,
                strong=strong,
                sent=sent,
                bits=bits,
                change=change,
            )
            return ~(strong | sent)

        try:
            self._watch = True
            self._writer_request = theta, vector, writing
            keep, values = self.suffix(ids, loc, weight, "direct", select)
            pending = ~(log["strong"] | log["sent"])
            if not torch.equal(pending.nonzero().flatten(), keep):
                raise RuntimeError("Changed row order")
            tail = log["score"].new_zeros(8)
            tail[keep] = values
            change = log["change"]
            final = torch.where(pending & (change != 0), tail + change, tail)
            if not torch.isfinite(final).all():
                raise ArithmeticError("Nonfinite tail")
            log["bits"][keep] = final[keep] > 0
            log.update(tail=tail, final=final, pending=pending)
            return log
        finally:
            self._watch = False
            self._post = self._writer_request = self._writer_trace = None
