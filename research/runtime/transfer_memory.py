def normalized_vote(row, mask):
    a, b = row["features"]
    first, second = row["history"]
    parity = (a & (mask & 1)) ^ (b & (mask >> 1))
    return (first + (second ^ (mask >> 1)) - 1) * (1 - 2 * parity)
