"""R7704. Independent quantitative comparisons for software and operations."""

from math import comb


def ceildiv(n, k):
    return (n + k - 1) // k


def bump(v, minor):
    a, b, c = map(int, v.split("."))
    return f"{a}.{b + minor}.{0 if minor else c + 1}"


def _pagination():
    return (
        (
            "first versus last zero based index on numbered page",
            (lambda p, n: (p - 1) * n, lambda p, n: p * n - 1),
            (17, 25),
            (9, 80),
            (23, 16),
            (12, 50),
        ),
        (
            "number of pages versus length of nonempty final page",
            (lambda n, k: ceildiv(n, k), lambda n, k: (n - 1) % k + 1),
            (1254, 40),
            (837, 50),
            (2217, 80),
            (1073, 35),
        ),
        (
            "offset after full fetch versus overlapping fetch",
            (
                lambda offset, count, overlap: offset + count,
                lambda offset, count, overlap: offset + count - overlap,
            ),
            (540, 48, 7),
            (218, 72, 15),
            (672, 90, 11),
            (345, 88, 24),
        ),
        (
            "pages for two independent lists versus merged list",
            (
                lambda a, b, n: ceildiv(a, n) + ceildiv(b, n),
                lambda a, b, n: ceildiv(a + b, n),
            ),
            (512, 204, 50),
            (723, 642, 40),
            (811, 307, 100),
            (675, 921, 50),
        ),
    )


def _workers():
    return (
        (
            "total fixed versus exponential retry waits",
            (
                lambda delay, retries: delay * retries,
                lambda delay, retries: delay * (2**retries - 1),
            ),
            (13, 3),
            (11, 3),
            (12, 2),
            (14, 2),
        ),
        (
            "queue drain minutes with arrivals paused versus ongoing",
            (
                lambda q, rate, incoming: ceildiv(q, rate),
                lambda q, rate, incoming: ceildiv(q, rate - incoming),
            ),
            (720, 24, 8),
            (924, 42, 14),
            (865, 35, 15),
            (1012, 22, 7),
        ),
        (
            "job slots available after active versus active and reserved",
            (
                lambda nodes, slots, used, held: nodes * slots - used,
                lambda nodes, slots, used, held: nodes * slots - used - held,
            ),
            (18, 16, 75, 32),
            (25, 12, 82, 44),
            (34, 8, 43, 27),
            (21, 20, 63, 13),
        ),
        (
            "retry attempts versus original jobs among executed attempts",
            (
                lambda jobs, failed, repeats: failed * repeats,
                lambda jobs, failed, repeats: jobs,
            ),
            (84, 17, 3),
            (66, 13, 2),
            (93, 15, 4),
            (78, 12, 3),
        ),
    )


def _telemetry():
    return (
        (
            "log line bytes with LF versus JSON array of quoted strings",
            (lambda n, w: n * (w + 1), lambda n, w: n * (w + 3) + 1),
            (17, 34),
            (24, 19),
            (33, 21),
            (13, 55),
        ),
        (
            "sampled events on first versus final positions of each stride",
            (lambda n, stride: ceildiv(n, stride), lambda n, stride: n // stride),
            (983, 17),
            (1457, 23),
            (865, 13),
            (1924, 32),
        ),
        (
            "dropped versus passed requests under burst cap",
            (lambda incoming, cap: incoming - cap, lambda incoming, cap: cap),
            (857, 624),
            (924, 711),
            (612, 308),
            (762, 493),
        ),
        (
            "full daily log copies versus hourly incremental snapshots",
            (
                lambda days, size, changes: days * size,
                lambda days, size, changes: size + (days * 24 - 1) * changes,
            ),
            (7, 68, 2),
            (4, 97, 3),
            (10, 72, 1),
            (5, 113, 4),
        ),
    )


def _storage():
    return (
        (
            "disk capacity with mirroring versus one parity drive",
            (lambda n, gb: n // 2 * gb, lambda n, gb: (n - 1) * gb),
            (6, 110),
            (8, 95),
            (4, 180),
            (10, 78),
        ),
        (
            "empty disk before versus after reserving scratch percent",
            (
                lambda total, used, p: total - used,
                lambda total, used, p: total - used - total * p // 100,
            ),
            (960, 513, 10),
            (820, 363, 15),
            (780, 410, 5),
            (650, 277, 20),
        ),
        (
            "unique object storage versus logical bytes after copies",
            (
                lambda count, size, duplicates: (count - duplicates) * size,
                lambda count, size, duplicates: count * size,
            ),
            (31, 21, 9),
            (28, 17, 11),
            (45, 16, 4),
            (26, 34, 7),
        ),
        (
            "entries in sparse versus dense decimal matrix export",
            (lambda n, m, nonzero: nonzero, lambda n, m, nonzero: n * m),
            (21, 34, 174),
            (28, 27, 532),
            (19, 42, 348),
            (38, 16, 257),
        ),
    )


def _releases():
    return (
        (
            "semantic version patch versus minor bump",
            (lambda v: bump(v, 0), lambda v: bump(v, 1)),
            ("2.6.3",),
            ("7.1.4",),
            ("3.4.8",),
            ("1.7.2",),
        ),
        (
            "container prerelease versus development tag",
            (
                lambda major, minor, build: f"v{major}.{minor}-pre{build}",
                lambda major, minor, build: f"v{major}.{minor}-dev{build}",
            ),
            (2, 6, 14),
            (4, 1, 27),
            (5, 3, 59),
            (1, 8, 38),
        ),
        (
            "build number decimal versus hexadecimal field",
            (lambda n: f"B{n:04d}", lambda n: f"B{n:04X}"),
            (4095,),
            (1234,),
            (8191,),
            (6144,),
        ),
        (
            "artifact shard zero based versus human numbered labels",
            (lambda n, k: f"part-{n % k:02}", lambda n, k: f"part-{n % k + 1:02}"),
            (193, 16),
            (538, 20),
            (847, 24),
            (325, 32),
        ),
    )


def _metrics():
    return (
        (
            "sample latency median versus nearest rank p95",
            (
                lambda x: sorted(x)[len(x) // 2],
                lambda x: sorted(x)[ceildiv(95 * len(x), 100) - 1],
            ),
            ([35, 27, 64, 82, 46],),
            ([71, 55, 23, 39, 60],),
            ([24, 51, 66, 32, 29],),
            ([75, 48, 92, 84, 36],),
        ),
        (
            "mean CPU percent versus range across workers",
            (lambda x: sum(x) // len(x), lambda x: max(x) - min(x)),
            ([34, 79, 61],),
            ([23, 92, 35],),
            ([80, 68, 44],),
            ([51, 80, 83],),
        ),
        (
            "cache hit percent per request versus per transferred byte",
            (
                lambda hits, total, bytes_hit, bytes_all: 100 * hits // total,
                lambda hits, total, bytes_hit, bytes_all: 100 * bytes_hit // bytes_all,
            ),
            (88, 110, 903, 1050),
            (63, 90, 765, 850),
            (81, 100, 525, 700),
            (77, 140, 814, 1100),
        ),
        (
            "whole incident minutes spent versus remaining on monthly allowance",
            (lambda budget, a, b: a + b, lambda budget, a, b: budget - a - b),
            (95, 23, 18),
            (87, 37, 25),
            (91, 13, 14),
            (98, 21, 17),
        ),
    )


def _arrays():
    return (
        (
            "tensor dimensions after reducing first versus second axis",
            (lambda a, b, c: (b, c), lambda a, b, c: (a, c)),
            (13, 32, 47),
            (22, 36, 18),
            (17, 41, 29),
            (28, 34, 55),
        ),
        (
            "array shape after valid versus full one dimensional convolution",
            (lambda n, k: n - k + 1, lambda n, k: n + k - 1),
            (128, 11),
            (240, 13),
            (192, 17),
            (350, 21),
        ),
        (
            "self join cardinality with all pairs versus strict upper triangle",
            (lambda s: int(s.split()[0]) ** 2, lambda s: comb(int(s.split()[0]), 2)),
            ("21 rows",),
            ("27 rows",),
            ("16 rows",),
            ("23 rows",),
        ),
        (
            "first versus last validation fold with remainder allocated last",
            (lambda n, f: n // f, lambda n, f: n // f + n % f),
            (529, 7),
            (732, 9),
            (952, 13),
            (485, 6),
        ),
    )


def _billing():
    return (
        (
            "compute minute charges rounded per job versus rounded after batching",
            (
                lambda a, b, c: ceildiv(a, 60) + ceildiv(b, 60) + ceildiv(c, 60),
                lambda a, b, c: ceildiv(a + b + c, 60),
            ),
            (321, 243, 187),
            (451, 422, 611),
            (515, 182, 242),
            (382, 727, 601),
        ),
        (
            "cloud seat cost at committed versus on demand rates",
            (lambda n, base, extra: n * base, lambda n, base, extra: n * extra),
            (21, 16, 25),
            (34, 15, 19),
            (13, 23, 31),
            (18, 21, 30),
        ),
        (
            "backup egress billed on excess bytes versus all bytes after crossing cap",
            (lambda n, cap, p: (n - cap) * p, lambda n, cap, p: n * p),
            (145, 64, 5),
            (197, 88, 4),
            (256, 95, 3),
            (121, 51, 7),
        ),
        (
            "monthly allocation spread across all tenants versus active tenants",
            (
                lambda cost, all_count, active: cost // all_count,
                lambda cost, all_count, active: cost // active,
            ),
            (840, 21, 12),
            (972, 27, 18),
            (1260, 28, 20),
            (1056, 24, 16),
        ),
    )


def factory() -> tuple:
    return (
        _pagination()
        + _workers()
        + _telemetry()
        + _storage()
        + _releases()
        + _metrics()
        + _arrays()
        + _billing()
    )
