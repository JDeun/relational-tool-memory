"""Four-way day prediction through the frozen final MLP or its output head."""

from numbers import Integral

import torch
from rtm_repair_memolearn_tail import Tail


def days_ids(tokenizer):
    """Return the distinct single-token IDs for days 1 to 4 in class order."""
    ids = []
    for day in ("1", "2", "3", "4"):
        encoded = tokenizer(day, add_special_tokens=False).input_ids
        if (
            len(encoded) != 1
            or not isinstance(encoded[0], Integral)
            or isinstance(encoded[0], bool)
            or encoded[0] < 0
            or encoded[0] in ids
            or tokenizer.decode(encoded) != day
        ):
            raise ValueError("Each day must round-trip as a distinct single token")
        ids.append(int(encoded[0]))
    return ids


class MultiTail(Tail):
    """Replay four answer logits using the same frozen backbone for both paths."""

    def __init__(self, net, ids):
        ids = torch.as_tensor(ids)
        if (
            ids.shape != (4,)
            or ids.dtype not in (torch.int32, torch.int64)
            or ids.unique().numel() != 4
            or not ((ids >= 0) & (ids < net.lm_head.weight.shape[0])).all()
        ):
            raise ValueError("Expected four distinct output token IDs in range")
        # Tail initializes the model-specific decoder state with a binary head.
        # Replace only the detached projection rows and the live selection IDs.
        super().__init__(net, ids[:2])
        self.ids = ids.to(device=self.head.weight.device, dtype=torch.long).clone()
        self.weight = self.head.weight.detach().index_select(0, self.ids)
        if self.head.bias is not None:
            self.bias = self.head.bias.detach().index_select(0, self.ids)

    def _updated(self, final, delta):
        if (
            final.ndim != 2
            or final.shape[1] != self.width
            or not final.is_floating_point()
            or not torch.is_tensor(delta)
            or delta.shape != final.shape
            or not delta.is_floating_point()
            or delta.device != final.device
        ):
            raise ValueError("Expected one floating-point delta per final state")
        return (final + delta).to(final.dtype)

    def external(self, final, delta):
        """Apply the caller-scaled change after final normalization, before projection."""
        self._guard()
        return self.project(self._updated(final, delta))

    @torch.no_grad()
    def live_external(self, x, delta):
        """Run the native head and logit cap, reporting the realized L2 change."""
        self._guard()
        norm = None

        def edit(module, args):
            nonlocal norm
            h = args[0]
            if norm is not None or h.shape != (len(x), 1, self.width):
                raise ValueError("Unexpected output head input or repeated invocation")
            updated = self._updated(h[:, -1], delta)
            norm = (updated - h[:, -1]).norm(dim=1)
            return (updated[:, None, :], *args[1:])

        with self.head.register_forward_pre_hook(edit):
            logits = self._forward(x)
        if norm is None:
            raise ValueError("Missing external intervention")
        return logits, norm
