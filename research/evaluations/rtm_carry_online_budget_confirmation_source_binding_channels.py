"""R5674. Extract R5665's two frozen memory reads before the risk decoder."""

from itertools import product

import torch

from rtm_model.memory import (
    FEATURES,
    WIDTH,
    Observation,
    RelationMemory,
    check_descriptor,
)

CASES = tuple(product(range(4), range(2), range(2), range(2)))
SEEDS = (566500, 566501, 566502)
ARMS = ("grouped", "ungrouped", "individual", "removed", "swap", "sham")


def descriptor(k, cell):
    if k not in range(4) or cell not in (0, 1):
        raise ValueError("Unknown capability or context")
    return (*[int(j == k) for j in range(4)], int(cell), 0, 1)


def observations(k, a, r, c):
    """Reconstruct source membership from the observed report, without a target."""
    if (k, a, r, c) not in CASES:
        raise ValueError("Unknown binding case")
    records = [
        Observation(
            f"{profile}{rejected}",
            "AB"[a ^ (profile * r) ^ rejected],
            descriptor(k, profile),
            rejected,
        )
        for profile, rejected in product(range(2), repeat=2)
    ]
    return (*records, Observation("c", "C", descriptor(k, 0), int(c)))


def load(data, seed_index):
    """Load the grouped writer only, preserving the caller's CPU RNG stream."""
    if (
        type(seed_index) is not int
        or seed_index not in range(len(SEEDS))
        or int(data["run"]) != 5665
        or tuple(data["seeds"].tolist()) != SEEDS
        or tuple(data["arms"].tolist()) != ARMS
        or tuple(map(tuple, data["cases"].tolist())) != CASES
    ):
        raise ValueError("Expected R5665 run, seed, arm and case order")
    with torch.random.fork_rng(devices=[]):
        model = RelationMemory().double().eval().requires_grad_(False)
    prefix = f"s{seed_index}_grouped_"
    expected = model.state_dict()
    keys = {k[len(prefix) :] for k in data if k.startswith(prefix)}
    if keys != set(expected):
        raise ValueError("Missing or unexpected grouped parameters")
    params = {}
    for name, reference in expected.items():
        value = torch.as_tensor(data[prefix + name])
        if (
            value.dtype != torch.float64
            or value.shape != reference.shape
            or not value.isfinite().all()
        ):
            raise ValueError(f"Invalid grouped parameter {name}")
        params[name] = value
    model.load_state_dict(params, strict=True)
    return model


@torch.no_grad()
def _read(model, records, queries, *, require_support):
    if not isinstance(model, RelationMemory) or model.key.weight.dtype != torch.float64:
        raise ValueError("Expected a double-precision RelationMemory")
    for query in queries:
        check_descriptor(query)
    items = [model.observation_batch(rows)[1:] for rows in records]
    state = model.write_state(*(torch.cat(v) for v in zip(*items, strict=True)))
    query = model.key.weight.new_tensor(queries).unsqueeze(1)
    if require_support and not model.supported(state, query).all():
        raise ArithmeticError("Missing support for a canonical R5665 query")

    # Capture the actual inputs to the final decoder, before its first linear
    # layer. The query descriptor itself is excluded from both returned channels.
    captured = []
    handle = model.read.register_forward_pre_hook(
        lambda _, args: captured.append(args[0])
    )
    try:
        logits = model.read_state(state, query).squeeze(1)
    finally:
        handle.remove()
    if len(captured) != 1 or captured[0].shape != (
        len(records),
        1,
        FEATURES + 2 * WIDTH,
    ):
        raise ArithmeticError("Unexpected memory decoder layout")
    header, experience, relation = captured[0].split((FEATURES, WIDTH, WIDTH), dim=-1)
    if (
        not torch.equal(header, query)
        or not captured[0].isfinite().all()
        or not logits.isfinite().all()
    ):
        raise ArithmeticError("Invalid memory read")
    return experience[:, 0].clone(), relation[:, 0].clone(), logits


def extract(model, observations, query):
    """Read one ledger without changing it. Unsupported ledgers return raw diagnostics."""
    return _read(model, [observations], [tuple(query)], require_support=False)


def channels(data, seed_index):
    """Return [32,32] experience and relation channels and [32] raw logits."""
    model = load(data, seed_index)
    records = [observations(*case) for case in CASES]
    queries = [descriptor(k, 1) for k, _, _, _ in CASES]
    experience, relation, logits = _read(model, records, queries, require_support=True)
    # Open the reference probabilities only after extracting both channels.
    reference = torch.as_tensor(data[f"s{seed_index}_probabilities"])
    if reference.shape != (len(ARMS), len(CASES)) or reference.dtype != torch.float64:
        raise ValueError("Expected R5665 arm-by-case probabilities")
    torch.testing.assert_close(logits.sigmoid(), reference[0], rtol=0, atol=1e-10)
    return experience, relation, logits
