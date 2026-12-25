"""Recompute a frozen write direction and both proxies from amended evidence."""

import numpy as np
import rtm_repair_memodaydory_slope_fit as fit


class Gram:
    """Retain only active FP32 rows, plus response factors and a dual kernel.

    apply() takes a *complete* snapshot of logical edits. It never reuses a
    previous direction or response, even if only one label changed.
    """

    __slots__ = (
        "bit",
        "factors",
        "gradient",
        "h",
        "kernel",
        "length",
        "scenario",
        "size",
    )

    def __init__(self, h, gradient, margin, a, scenario, bit):
        if type(h) is not np.ndarray or h.ndim != 2 or not h.size:
            raise ValueError("Expected a nonempty matrix")
        n = len(h)
        for item, shape, kind in (
            (h, h.shape, np.float32),
            (gradient, h.shape, np.float32),
            (margin, (n,), np.float32),
            (a, (n,), np.float64),
            (scenario, (n,), np.int64),
            (bit, (n,), np.int64),
        ):
            if type(item) is not np.ndarray:
                raise ValueError("Invalid source")
            fit._array(item, shape, kind)
        if (
            (scenario < 0).any()
            or (scenario >= 8).any()
            or (bit < 0).any()
            or (bit >= 4).any()
        ):
            raise ValueError("Invalid evidence indexing")
        active = a != 0
        if not active.any():
            raise ValueError("No active evidence")
        self.h = h[active]
        self.gradient = gradient[active]
        self.scenario = scenario[active]
        self.bit = bit[active]
        x = self.h.astype(np.float64)
        self.length = np.maximum(np.linalg.norm(x, axis=1), 1e-12)
        x /= self.length[:, None]
        self.kernel = x @ x.T
        self.kernel.flat[:: len(x) + 1] += 1
        self.size = np.linalg.norm(self.gradient.astype(np.float64), axis=1)
        sign = np.array([-1.0, 1.0])
        # Keep the two branches separate to avoid cancellation at saturation.
        with np.errstate(under="ignore"):
            self.factors = (
                a[active, None]
                * sign
                * np.exp(-np.logaddexp(0.0, sign * margin[active, None]))
            )
        for k in self.__slots__:
            arr = getattr(self, k)
            if not np.isfinite(arr).all() or not arr.flags.owndata:
                raise ValueError("Invalid retained array")
            arr.flags.writeable = False

    @property
    def nbytes(self):
        return sum(getattr(self, k).nbytes for k in self.__slots__)

    def apply(self, codes):
        if (
            type(codes) is not np.ndarray
            or codes.shape != (8,)
            or codes.dtype != np.uint8
            or (codes > 16).any()
        ):
            raise ValueError("Expected eight four-bit codes or 16 for deletion")
        per_row = codes[self.scenario]
        if (per_row == 16).any():
            idx = np.flatnonzero(per_row != 16)
            if not len(idx):
                raise ValueError("No active evidence")
            kernel = self.kernel[np.ix_(idx, idx)]
        else:
            idx = slice(None)
            kernel = self.kernel
        targets = (per_row[idx] >> self.bit[idx]) & 1
        weights = self.factors[idx][np.arange(len(targets)), targets]
        grad = self.gradient[idx].astype(np.float64)
        direction = weights @ grad
        norm = np.linalg.norm(direction)
        fit._check_direction(norm, np.abs(weights) @ self.size[idx])
        vector = (direction / norm).astype(np.float32)
        response = grad @ vector.astype(np.float64)
        dual = np.linalg.solve(kernel, response)
        # X.T @ dual = h.T @ (dual / length). No saved normalized FP64 matrix.
        direct = (self.h[idx].astype(np.float64).T @ (dual / self.length[idx])).astype(
            np.float32
        )
        mean = np.asarray(response.mean(), dtype=np.float32)
        if not np.isfinite(direct).all() or not np.isfinite(mean):
            raise ValueError("Nonfinite proxy")
        return {"vector": vector, "mean": mean, "direct": direct}
