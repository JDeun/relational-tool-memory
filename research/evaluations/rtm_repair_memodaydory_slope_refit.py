"""Full recomputation of a slope fit after replacing or deleting scenario labels."""

import numpy as np
import rtm_repair_memodaydory_slope_fit as slope_fit


class Refit:
    """Keep a private snapshot of the input rows, optionally dropping zero writes."""

    __slots__ = ("_arrays",)

    def __init__(self, h, gradient, margin, a, scenario, bit, *, trim=False):
        if type(trim) is not bool:
            raise ValueError("Expected a boolean trim flag")
        if type(h) is not np.ndarray or h.ndim != 2 or not h.size:
            raise ValueError("Expected a nonempty hidden-state matrix")
        n = len(h)
        for name, x, dtype, shape in (
            ("h", h, np.float32, h.shape),
            ("gradient", gradient, np.float32, h.shape),
            ("margin", margin, np.float32, (n,)),
            ("a", a, np.float64, (n,)),
            ("scenario", scenario, np.int64, (n,)),
            ("bit", bit, np.int64, (n,)),
        ):
            if (
                type(x) is not np.ndarray
                or x.shape != shape
                or x.dtype != dtype
                or not np.isfinite(x).all()
            ):
                raise ValueError(f"Invalid {name} array")
        if ((scenario < 0) | (scenario > 7) | (bit < 0) | (bit > 3)).any():
            raise ValueError("Invalid scenario or question/source index")

        keep = a != 0 if trim else None
        rows = (h, gradient, margin, a, scenario, bit)
        self._arrays = tuple(x[keep] if trim else x.copy(order="C") for x in rows)
        for x in self._arrays:
            x.setflags(write=False)

    @property
    def nbytes(self):
        """Count only retained array payloads, excluding temporary fit storage."""
        return sum(x.nbytes for x in self._arrays)

    def apply(self, codes):
        """Refit from scratch. Bit 2*question+source is the new target, 16 deletes."""
        if (
            type(codes) is not np.ndarray
            or codes.shape != (8,)
            or codes.dtype != np.uint8
            or (codes > 16).any()
        ):
            raise ValueError("Expected eight uint8 correction codes in [0,16]")
        h, gradient, margin, a, scenario, bit = self._arrays
        assigned = codes[scenario]
        keep = assigned != 16
        if not keep.any():
            raise ValueError("No active writes")
        target = ((assigned >> bit) & 1).astype(bool)
        if keep.all():
            return slope_fit.fit(h, gradient, margin, target, a)
        return slope_fit.fit(
            h[keep], gradient[keep], margin[keep], target[keep], a[keep]
        )
