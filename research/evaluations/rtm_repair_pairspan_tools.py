"""R7312. Eight offline operation pairs with matched output lengths and digit counts."""

import operator
import re

import numpy as np

NAMES = (
    (
        "Give the first exact share of a total split by integer weights (total a b)",
        "Give the second exact share of a total split by integer weights (total a b)",
    ),
    (
        "Find the earliest event ID in UTC (same local date, ID@HH:MM followed by signed offset hours)",
        "Find the latest event ID in UTC (same local date, ID@HH:MM followed by signed offset hours)",
    ),
    (
        "Interpolate RGB from left and right, rounding halves up (left|right|up|down)",
        "Interpolate RGB from up and down, rounding halves up (left|right|up|down)",
    ),
    (
        "Raise each pitch class by the given semitones modulo 12 (shift|classes), using two digits",
        "Lower each pitch class by the given semitones modulo 12 (shift|classes), using two digits",
    ),
    (
        "Fill each missing reading (?) with the nearest known reading before it",
        "Fill each missing reading (?) with the nearest known reading after it",
    ),
    (
        "Move crates one at a time and return the destination (count source destination, top at right)",
        "Move crates as one intact block and return the destination (count source destination, top at right)",
    ),
    (
        "Find CSS border-box width from content width, height, padding top right bottom left and uniform border",
        "Find CSS border-box height from content width, height, padding top right bottom left and uniform border",
    ),
    (
        "Evaluate a polynomial at x with highest power first (x|coefficients)",
        "Evaluate a polynomial at x with constant term first (x|coefficients)",
    ),
)

_VALUES = (
    (
        "5833 12 7",
        "30108 16 23",
        "10656 19 5",
        "11235 3 18",
        "14278 14 8",
        "13653 11 26",
        "15548 25 27",
        "22484 24 20",
        "11936 13 3",
        "8194 14 20",
        "8058 6 28",
        "11590 13 6",
        "3330 4 6",
        "12540 15 5",
        "10584 11 17",
        "13120 27 13",
        "12027 28 29",
        "12888 20 16",
        "22246 24 25",
        "9546 25 18",
    ),
    (
        "ZQS@12:29-05 DAE@15:15+03 UKI@03:38+11 LJK@08:06-11",
        "IQP@09:22+10 EWN@14:19+06 LLB@09:07-05 ZZN@03:18-03",
        "UIH@23:55-04 HLW@11:59+08 UXO@11:04-08 UHN@09:09-08",
        "EWP@01:54+02 AYH@21:44-08 JDS@02:32-07 NFV@02:23+03",
        "XBC@08:46+08 HFL@19:27+12 EXF@18:33+11 TBU@13:28-04",
        "EQC@21:37+13 ZHG@07:15+03 ZJQ@23:29+11 LER@03:57+02",
        "RDE@03:26+09 WXE@15:13-07 YOO@03:36+12 PDK@10:41+03",
        "BMD@20:29-07 AIB@09:17+08 ZAZ@12:05-07 MZT@17:44-03",
        "TOI@04:43+01 KIT@14:48-07 SRW@01:13-08 EPY@22:43-11",
        "OEC@14:27+02 QBG@01:56-11 SYQ@04:05-05 GQX@03:53+09",
        "BDF@17:06+06 CMG@15:17+12 YPA@17:49-06 NRS@22:27+14",
        "EMZ@04:08+02 YQA@07:42+07 NBA@00:54+09 GLR@09:40+09",
        "EOP@18:32+10 UXK@00:35-03 MSQ@00:05-07 KRL@04:02+03",
        "OJD@21:15+14 ITI@05:01-06 CVZ@04:14+13 NBL@07:47-11",
        "PWK@12:49+10 DGS@11:47+13 KRH@23:45+14 QWB@17:56+10",
        "LES@00:06+02 EVW@07:33-03 EJM@10:01+08 SDS@08:40+09",
        "ENI@19:11+00 FRZ@06:00+14 VXZ@11:33-04 EFH@11:35+06",
        "HHP@15:40-06 ZSS@23:57-11 XAC@03:39+02 CSJ@12:18+10",
        "JSE@18:49+10 NRS@06:58-05 WBE@07:59-04 HWG@00:53-07",
        "HJH@04:25+10 QEP@12:00-05 TQA@20:24+14 CZJ@23:04-09",
    ),
    (
        "200 175 111|235 146 119|131 190 219|161 113 158",
        "247 212 123|174 232 228|234 204 194|194 181 112",
        "144 206 139|190 190 104|195 253 153|132 136 249",
        "106 202 166|226 190 233|180 217 229|155 133 119",
        "251 254 128|194 205 191|210 167 131|125 239 231",
        "120 192 130|229 190 142|233 159 171|207 107 199",
        "254 114 156|206 219 145|181 163 209|139 183 110",
        "177 235 175|141 248 200|119 224 129|216 254 141",
        "217 110 173|186 169 227|207 122 217|238 178 219",
        "215 138 208|226 110 227|107 142 109|167 109 194",
        "144 105 141|154 114 183|113 231 134|165 255 177",
        "108 109 222|205 181 110|237 230 190|181 145 132",
        "137 142 110|130 216 145|180 235 218|249 180 166",
        "185 247 108|191 228 181|125 183 189|192 114 126",
        "202 244 190|217 232 175|221 138 234|251 239 238",
        "224 120 255|185 214 184|245 139 109|152 176 254",
        "167 199 199|164 200 145|233 178 130|224 167 175",
        "225 168 190|119 127 236|104 231 159|163 109 208",
        "188 252 144|211 249 218|136 110 125|164 109 139",
        "151 214 105|140 117 203|246 194 166|175 167 154",
    ),
    (
        "3|04 02 01 02 08",
        "2|00 06 03 09",
        "9|11 04 06 08 02 07",
        "7|06 00 06 10 04",
        "1|01 07 05 03",
        "8|04 08 11 10 11",
        "11|06 09 10 09",
        "10|10 08 04 10",
        "8|02 09 01 04 00 01 08",
        "4|02 10 04 01 02 01",
        "10|03 05 00 00 07 02",
        "9|00 01 02 01 07 09 04",
        "7|03 09 04 07 04 08 09",
        "5|08 08 00 06 09",
        "5|03 10 10 01 10 03",
        "1|07 08 05 02 04 08 03",
        "5|10 00 06 00 03",
        "2|05 04 07 05 03",
        "8|07 04 04 10 00",
        "8|03 00 06 05 03 11",
    ),
    (
        "98 46 90 ? 66 ? 12",
        "45 ? ? ? ? 49",
        "80 ? 61 ? 19 ? ? 66",
        "43 ? 71 18 ? ? 85",
        "99 ? ? ? ? 56",
        "30 ? 41 ? 69 86",
        "11 93 ? ? ? 81 64 25",
        "75 ? 99 88 ? 10 30",
        "98 ? 82 ? ? 69 23",
        "16 26 ? 57 13 ? ? 76",
        "78 ? ? 71 96 ? 35 90",
        "11 ? ? ? ? 71",
        "80 ? 70 97 ? 81 71 ? 12",
        "32 ? 69 36 ? 76 26 35 46",
        "74 43 19 ? 94 93 ? 87",
        "34 95 39 65 ? 52 ? 55 12",
        "24 32 42 ? ? 17 25",
        "55 13 63 ? ? ? 93 80",
        "82 80 ? ? ? 68 97",
        "54 90 52 ? ? 60",
    ),
    (
        "3 YNPRFQWG JV",
        "5 WEDXBAK MLR",
        "6 HALVIQ GJ",
        "2 XZUGML YSE",
        "5 BIHVU MXQW",
        "5 PHFWO MU",
        "4 RBYMI ADS",
        "2 DZWB AOQJM",
        "5 BSGDR QH",
        "6 TWOCLYA IHM",
        "2 OKDRW PYCBU",
        "7 WKUBYQR JOVG",
        "3 GWVY IASFP",
        "7 SFNUWYDA JI",
        "2 EZXKC MGSV",
        "3 QBFAKT IPC",
        "5 OGIANJ RLUS",
        "6 FUAGOKP TR",
        "3 FHTR ZSNL",
        "3 FTBKXI DW",
    ),
    (
        "2047 2246 90 55 24 69 6",
        "1696 1552 4 83 87 17 3",
        "1818 1752 41 16 84 58 9",
        "1680 1669 83 36 90 64 5",
        "1204 1424 66 3 4 76 2",
        "2290 1726 87 55 72 49 9",
        "2395 1415 33 23 73 30 9",
        "1352 2261 18 17 69 38 5",
        "2340 1585 21 11 57 20 5",
        "1680 2396 56 38 55 38 6",
        "2086 1355 76 78 54 32 7",
        "1237 1513 81 40 10 41 6",
        "1219 2170 45 83 36 36 9",
        "1962 1483 50 33 21 35 3",
        "1626 2396 65 17 27 45 2",
        "1639 1389 25 86 72 19 1",
        "1333 1532 41 28 44 71 3",
        "2353 1188 89 23 53 32 9",
        "2045 1533 19 89 70 18 7",
        "1245 1433 88 27 55 53 9",
    ),
    (
        "6|10 14 2 25 4",
        "2|7 5 18 14 22",
        "7|20 11 26 16 19 18",
        "6|17 4 5 23",
        "4|7 19 11 17 19 20",
        "7|21 9 17 16 3",
        "7|10 16 3 13",
        "3|26 6 17 21 21 13",
        "9|21 16 13 13 9 18",
        "7|21 6 3 24 17 22",
        "8|6 17 22 6",
        "4|17 26 18 20 3",
        "3|11 9 7 13 26 24",
        "3|8 14 4 5",
        "5|26 5 14 13 20",
        "6|4 11 13 13",
        "8|19 4 16 20 16",
        "4|4 9 19 18 20",
        "7|3 20 12 14 23 14",
        "8|19 7 6 2 12",
    ),
)


def bank() -> np.ndarray:
    """Return four archive inputs followed by sixteen new requests per pair."""
    return np.asarray(_VALUES, dtype=str)


def _event(text, side):
    minutes = {}
    for field in text.split():
        match = re.fullmatch(r"(\w+)@(\d\d):(\d\d)([+-]\d\d)", field)
        if not match:
            raise ValueError("Expected ID@HH:MM with a signed two-digit hour offset")
        name, h, m, offset = match.groups()
        if (
            name in minutes
            or int(h) > 23
            or int(m) > 59
            or not -12 <= int(offset) <= 14
        ):
            raise ValueError("Invalid event, time or offset")
        # Keep the date change when the UTC time crosses midnight.
        minutes[name] = (int(h) - int(offset)) * 60 + int(m)
    if len(minutes) < 2 or len(set(minutes.values())) != len(minutes):
        raise ValueError("Expected at least two distinct event times")
    return (max if side else min)(minutes, key=minutes.get)


def execute(g: int, side: int, x: str) -> str:
    """Compute either operation for an arbitrary valid input."""
    g, side = operator.index(g), operator.index(side)
    if g not in range(len(NAMES)) or side not in (0, 1):
        raise ValueError("Unknown operation")
    if (
        not isinstance(x, str)
        or not x
        or x.strip() != x
        or not x.isprintable()
        or chr(96) in x
        or " -> " in x
    ):
        raise ValueError("Invalid input literal")
    x = str(x)
    if g == 0:
        total, a, b = map(int, x.split())
        if min(total, a, b) <= 0 or total * a % (a + b):
            raise ValueError("Expected positive weights and exact integer shares")
        return str(total * (b if side else a) // (a + b))
    if g == 1:
        return _event(x, side)
    if g == 2:
        pixels = [list(map(int, p.split())) for p in x.split("|")]
        if len(pixels) != 4 or any(
            len(p) != 3 or min(p) < 0 or max(p) > 255 for p in pixels
        ):
            raise ValueError("Expected four RGB triples with byte values")
        a, b = pixels[2 * side : 2 * side + 2]
        return " ".join(str((u + v + 1) // 2) for u, v in zip(a, b, strict=True))
    if g == 3:
        semitones, sequence = x.split("|")
        delta = int(semitones)
        notes = list(map(int, sequence.split()))
        if delta < 0 or not notes or min(notes) < 0 or max(notes) >= 12:
            raise ValueError("Expected nonnegative shift and pitch classes 0 to 11")
        step = -delta if side else delta
        return " ".join(f"{(n + step) % 12:02d}" for n in notes)
    if g == 4:
        readings = x.split()
        if (
            readings[0] == "?"
            or readings[-1] == "?"
            or any(v != "?" and not v.isdecimal() for v in readings)
        ):
            raise ValueError("Expected numeric readings with known endpoints")
        step = -1 if side else 1
        for i in range(len(readings))[::step]:
            if readings[i] == "?":
                readings[i] = readings[i - step]
        return " ".join(readings)
    if g == 5:
        count, source, destination = x.split()
        n = int(count)
        if not (1 <= n <= len(source) and source.isalpha() and destination.isalpha()):
            raise ValueError("Expected a valid count and letter-labelled crates")
        block = source[-n:]
        return destination + (block if side else block[::-1])
    if g == 6:
        width, height, top, right, bottom, left, border = map(int, x.split())
        if min(width, height, top, right, bottom, left, border) < 0:
            raise ValueError("Expected nonnegative pixel counts")
        size = height + top + bottom if side else width + left + right
        return str(size + 2 * border)
    point, values = x.split("|")
    base = int(point)
    coefficients = list(map(int, values.split()))
    if not coefficients:
        raise ValueError("Missing polynomial coefficients")
    value = 0
    for c in reversed(coefficients) if side else coefficients:
        value = value * base + c
    return str(value)
