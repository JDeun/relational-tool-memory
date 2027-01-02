"""R6665. Certify feasible common mixtures against affine upper bounds."""

import numpy as np
import rtm_repair_orderprobe_frontier as frontier

grid = frontier.grid
data = grid.data
PINS = data.PINS
io = data.io
DEST = data.file(6665, "dual")


def verify(point, b):
    value = np.empty_like(b["score"])
    risk = np.empty_like(value)
    dual = np.empty_like(value)
    witness = np.empty((*value.shape, 2, 2), int)
    if np.any(b["price"] < 0) or not np.all((b["alpha"] >= 0) & (b["alpha"] <= 1)):
        raise ValueError("Infeasible mixture")
    for idx in np.ndindex(value.shape):
        k = idx[:-2]
        budget = b["limit"][idx[:-1]]
        weight = b["alpha"][idx]
        price = b["price"][idx]
        n = point.shape[-2] if idx[-1] else 1
        menu = point[k][list(grid.DIRECT), :n]
        refs = b["indices"][idx]
        readers, thresholds = np.divmod(refs, n)
        witness[idx] = np.stack((np.array(grid.DIRECT)[readers], thresholds), -1)
        selected = menu[readers, thresholds]
        value[idx], risk[idx] = np.array([1 - weight, weight]) @ selected
        dual[idx] = np.max(menu[..., 0] + price * (budget - menu[..., 1]))
        if risk[idx] > budget + 1e-12:
            raise ValueError("Risk budget exceeded")
    np.testing.assert_allclose(value, b["score"], rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(dual, value, rtol=0, atol=1.0e-12)
    if np.any(value[..., 0] > value[..., 1] + 1.0e-12):
        raise ArithmeticError("Nested menus")
    return {
        "value": value,
        "risk": risk,
        "dual": dual,
        "error": abs(dual - value),
        "witness": witness,
    }


def report():
    u = io.load(grid.DEST, PINS[6663])
    b = io.load(frontier.DEST, PINS[6664])
    return {
        "run": 6665,
        "registration": grid.REG,
        "sources": [PINS[6663], PINS[6664]],
        "layout": "Primal reward and expected loss from the same mixing weights, independent dual envelope at saved nonnegative prices. Witness stores reader and threshold indices per endpoint.",
    }, verify(u["point"], b)


if __name__ == "__main__":
    io.save(DEST, *report())
