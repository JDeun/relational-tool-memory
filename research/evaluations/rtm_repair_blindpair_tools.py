"""R7153. Eight new operation pairs on a shared set of unassigned inputs."""

import math
import operator
import shlex
import statistics
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from ipaddress import IPv4Network

import numpy as np

NAMES = (
    ("Show the UTC time in HH:MM", "Show the Korean standard time in HH:MM"),
    (
        "Read the source argument of a shell copy command",
        "Read the destination argument of a shell copy command",
    ),
    ("Find the lower median measurement", "Find the upper median measurement"),
    (
        "Separate interleaved text with the odd positions first",
        "Separate interleaved text with the even positions first",
    ),
    ("Form a lowercase hyphenated name", "Form an uppercase acronym"),
    ("Find the IPv4 network address", "Find the IPv4 broadcast address"),
    (
        "Count unordered selections without replacement",
        "Count ordered selections without replacement",
    ),
    (
        "Arrange words from shortest to longest",
        "Arrange words from longest to shortest",
    ),
)

_VALUES = (
    (
        "2024-11-02T16:52+04:00",
        "2025-05-30T03:27-05:00",
        "2023-08-16T10:21+05:30",
        "2026-12-01T22:49+01:00",
        "2021-11-18T05:17+08:00",
        "2027-07-26T08:01-03:00",
        "2024-02-29T11:24+13:00",
        "2020-04-08T13:32-06:00",
        "2022-09-10T17:09+05:45",
        "2028-10-03T21:16-07:00",
        "2025-06-04T00:44+02:00",
        "2023-11-17T19:05+03:30",
        "2022-03-06T14:39-11:00",
        "2029-05-22T07:18-08:00",
        "2020-08-09T09:46+07:00",
        "2026-07-14T23:36+10:00",
        "2017-02-11T15:12-04:00",
        "2015-10-12T06:53+09:30",
        "2023-12-31T20:33-05:00",
        "2025-01-01T01:57+12:45",
    ),
    (
        "cp 'cue sheet.txt' mix/notes.txt",
        'cp art/logo.svg "large mark.svg"',
        "cp east/bay.csv west/pier.csv",
        "cp 'red fox.jpg' 'wood trail.jpg'",
        "cp start.sh build/launch.sh",
        "cp 초안/지도.png '항로 안내.png'",
        'cp "July costs.csv" tax/table.csv',
        "cp bench/lib.toml dev/setup.toml",
        "cp dev/README 'quick start'",
        "cp year/2023.tif old/atlas.tif",
        r"cp car\ radio.wav audio/fm.wav",
        "cp scans/lobby.jpg 'visitor hall.jpg'",
        "cp 'cue 04.mp3' 'take 07.mp3'",
        "cp seed.db temp/garden.db",
        "cp 'hike #5.gpx' gps/ridge.gpx",
        'cp archive/note.md "Poem 3.md"',
        "cp docs/météo.pdf 'ciel bleu.pdf'",
        "cp cafe/menu.yml canteen/lunch.yml",
        "cp 'sample & rates.tsv' lab/doses.tsv",
        r"cp part.bin module\ backup.bin",
    ),
    (
        "15.32 14.97 16.78 15.09",
        "3.816 3.701 3.802 3.768 3.843 3.75",
        "-7.3 -8.2 -8.8 -7.9",
        "21.42 21.08 20.92 21.55",
        "0.016 0.012 0.011 0.021 0.018 0.027",
        "49.44 48.73 48.12 48.94",
        "27.41 29.65 28.96 27.98",
        "5.27 5.13 5.29 5.05 5.08 5.18",
        "93.14 93.68 92.75 93.59",
        "12.34 12.16 12.58 12.29",
        "62.45 61.97 62.06 62.38 62.11 62.59",
        "1.042 1.065 1.037 1.052",
        "-0.024 0.017 -0.036 0.029",
        "31.49 31.28 31.62 31.56 31.18 31.51",
        "104.78 103.15 104.26 104.51",
        "8.38 8.62 8.46 8.59",
        "89.37 87.63 88.48 88.15 88.96 89.24",
        "-14.52 -15.16 -14.89 -14.33",
        "44.63 44.27 45.91 44.89",
        "2.578 2.585 2.561 2.556 2.572 2.569",
    ),
    (
        "ablatsos",
        "JRAUVSAT",
        "lliemeek",
        "DDauwsnk",
        "caesdpaern",
        "13002742",
        "맑푸은른물빛",
        "324857",
        "EWAESSTT",
        "bsepaamn",
        "qmuaarrbtlze",
        "SFKT83",
        "rjuong",
        "agrrboovre",
        "bfiirsdh",
        "봄겨날울",
        "NGeoolnd",
        "bpraildagcee",
        "WP820236",
        "ssaalntd",
    ),
    (
        "Global Urban Mobility Forum",
        "northern sky survey",
        "Digital Archives Working Group",
        "Young Marine Biologists Club",
        "polar weather station",
        "Radio Signal Quality Monitor",
        "summer art festival",
        "Open Source Writers Guild",
        "town hall planning committee",
        "Road Safety Network",
        "deep space radar array",
        "Dance Exchange Project",
        "Alpine River Basin Study",
        "garden soil research lab",
        "Public Transit Advisory Board",
        "community health education center",
        "Eastern Shore Film Festival",
        "coastal bird observatory",
        "Museum Exhibit Design Team",
        "national cycling league",
    ),
    (
        "10.47.82.197/27",
        "172.19.21.40/20",
        "192.168.60.107/29",
        "10.80.54.118/22",
        "172.26.132.37/26",
        "192.168.211.52/23",
        "10.173.5.103/25",
        "10.27.25.189/18",
        "172.31.77.226/28",
        "192.168.47.109/30",
        "10.131.23.8/15",
        "172.17.172.141/21",
        "10.216.45.93/26",
        "192.168.104.195/27",
        "10.61.208.206/19",
        "172.20.89.122/23",
        "10.150.106.113/28",
        "192.168.122.12/29",
        "10.108.152.172/17",
        "172.22.119.88/25",
    ),
    (
        "17 6",
        "23 8",
        "34 4",
        "19 7",
        "25 5",
        "31 9",
        "48 6",
        "21 4",
        "15 7",
        "36 5",
        "42 8",
        "28 6",
        "54 4",
        "40 7",
        "29 5",
        "24 9",
        "58 6",
        "18 8",
        "37 4",
        "26 7",
    ),
    (
        "raven jay swan",
        "ring chime key whistle",
        "pebble sea tide",
        "줄 나침반 돛대",
        "snowflake ice frost winter",
        "violin drum banjo",
        "leaf sunflower ivy acorn",
        "noon afternoon evening",
        "school library yard",
        "water curd nectar tea",
        "queen ant soldier",
        "섬 고래상어 문어 돌고래",
        "cream sugarcane milk butter",
        "wire pin outlet",
        "motor bicycle bus traincar",
        "lemon fig melonseed",
        "cape glove hat scarfpin",
        "mint strawberry pea",
        "planet sun comet",
        "pear orchard plumtree fig",
    ),
)


def bank() -> np.ndarray:
    """Return four historical and sixteen follow-up inputs for each pair."""
    return np.asarray(_VALUES, dtype=str)


def _text(value):
    if (
        not isinstance(value, str)
        or not value
        or not value.isprintable()
        or value != value.strip()
        or "`" in value
    ):
        raise ValueError("Expected one printable text field")
    return str(value)


def execute(g: int, side: int, x: str) -> str:
    """Evaluate the operation directly on a literal without external I/O."""
    g, side = operator.index(g), operator.index(side)
    if g not in range(len(NAMES)) or side not in (0, 1):
        raise ValueError("Unknown operation")
    x = _text(x)
    if g == 0:
        instant = datetime.fromisoformat(x)
        if instant.tzinfo is None:
            raise ValueError("Input requires a time zone offset")
        zone = (timezone.utc, timezone(timedelta(hours=9)))[side]
        result = instant.astimezone(zone).strftime("%H:%M")
    elif g == 1:
        command, src, dst = shlex.split(x)
        if command != "cp":
            raise ValueError("Expected a copy command")
        result = (src, dst)[side]
    elif g == 2:
        values = [Decimal(token) for token in x.split()]
        if len(values) % 2 or not all(v.is_finite() for v in values):
            raise ValueError("Expected an even number of finite measurements")
        result = str((statistics.median_low, statistics.median_high)[side](values))
    elif g == 3:
        if len(x) % 2:
            raise ValueError("Expected two equal interleaved strings")
        result = x[side::2] + " " + x[1 - side :: 2]
    elif g == 4:
        words = x.split()
        result = (
            "".join(w[0] for w in words).upper() if side else "-".join(words).lower()
        )
    elif g == 5:
        subnet = IPv4Network(x, strict=False)
        result = str((subnet.network_address, subnet.broadcast_address)[side])
    elif g == 6:
        n, k = map(int, x.split())
        if not 0 <= k <= n <= 1000:
            raise ValueError("Expected sample and population sizes between 0 and 1000")
        result = str((math.comb, math.perm)[side](n, k))
    else:
        result = " ".join(sorted(x.split(), key=len, reverse=bool(side)))
    return _text(result)
