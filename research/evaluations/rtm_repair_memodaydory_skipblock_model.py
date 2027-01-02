"""A 23-layer path to the layer-31 probe, with optional full continuation."""

import torch
from rtm_repair_memodaydory_cut_model import Cut


class SkipBlock(Cut):
    """Bypass the same recurrent block for every token in every row."""

    _skip_block = False

    def layer(self, x, j, cond=None):
        if self._skip_block and 17 <= j <= 25:
            # No row-specific changes to shared prefix projections. Layer 26
            # consumes the entire residual stream, not only the edited endpoints.
            return x
        return super().layer(x, j, cond)

    @torch.no_grad()
    def skip(self, ids, loc, write, select):
        """Call write(16, h16) and select(31, h31) with Cut's private copies.

        The edited layer-16 output doubles as the surrogate layer-25 state.
        Unresolved rows continue from 32 using the original recurrent seam.
        Return their original row indices and final Yes-minus-No margins.
        """
        if self._skip_block or self._cut_request is not None:
            raise RuntimeError("Overlapping block skip")
        if (self.start, self.end, len(self.c["layer_types"])) != (14, 38, 52):
            raise ValueError("Expected the Dory 14/24/14 layer schedule")
        self._skip_block = True
        try:
            return self.cut(ids, loc, 16, 31, write, select)
        finally:
            self._skip_block = False
