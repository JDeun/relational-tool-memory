"""Independent arithmetic tool pairs with hand-calculated reference values."""


def pairs():
    """Return (tool, purposes, functions, H, P, Q, expected) in family order."""
    return (
        # Warehousing
        (
            "outbound_cartons",
            ("Pack both aisles together", "Pack each aisle separately"),
            (
                lambda east, west, size: (east + west + size - 1) // size,
                lambda east, west, size: (
                    (east + size - 1) // size + (west + size - 1) // size
                ),
            ),
            (83, 36, 13),
            (17, 33, 16),
            (42, 81, 19),
            (10, 10, 4, 5, 7, 8),
        ),
        (
            "picking_pay",
            ("Add a bonus per order", "Add a bonus per order line"),
            (
                lambda orders, flat, base, lines, rate: base + orders * flat,
                lambda orders, flat, base, lines, rate: base + lines * rate,
            ),
            (8, 37, 143, 12, 6),
            (9, 21, 227, 27, 7),
            (13, 14, 188, 41, 8),
            (439, 215, 416, 416, 370, 516),
        ),
        (
            "rack_capacity",
            ("Keep one level empty in each bay", "Keep one entire bay empty"),
            (
                lambda bays, levels, slots: bays * (levels - 1) * slots,
                lambda bays, levels, slots: (bays - 1) * levels * slots,
            ),
            (13, 6, 8),
            (7, 4, 19),
            (3, 8, 12),
            (520, 576, 399, 456, 252, 192),
        ),
        (
            "receiving_minutes",
            ("Unload trailers in whole waves", "Share unloading work across docks"),
            (
                lambda trucks, docks, time, setup: (
                    setup + ((trucks + docks - 1) // docks) * time
                ),
                lambda trucks, docks, time, setup: (
                    setup + (trucks * time + docks - 1) // docks
                ),
            ),
            (11, 4, 17, 6),
            (8, 5, 24, 11),
            (19, 6, 23, 9),
            (57, 53, 59, 50, 101, 82),
        ),
        # Marine navigation
        (
            "keel_clearance",
            ("Adjust chart depth for tide", "Correct the sounder for sensor depth"),
            (
                lambda chart, tide, reading, offset, draft: chart + tide - draft,
                lambda chart, tide, reading, offset, draft: reading + offset - draft,
            ),
            (316, 34, 338, 12, 211),
            (185, 57, 213, 17, 146),
            (421, 22, 453, 9, 327),
            (139, 139, 96, 84, 116, 135),
        ),
        (
            "corrected_heading",
            (
                "Apply east variation and west deviation",
                "Apply west variation and east deviation",
            ),
            (
                lambda variation, course, deviation: (
                    (course + variation - deviation) % 360
                ),
                lambda variation, course, deviation: (
                    (course - variation + deviation) % 360
                ),
            ),
            (19, 348, 4),
            (8, 278, 8),
            (3, 92, 14),
            (3, 333, 278, 278, 81, 103),
        ),
        (
            "cruising_range",
            ("Keep a fixed fuel reserve", "Reserve a percentage of the tank"),
            (
                lambda speed, burn, litres, percent, tank: (
                    (tank - litres) * speed // burn
                ),
                lambda speed, burn, litres, percent, tank: (
                    tank * (100 - percent) * speed // (100 * burn)
                ),
            ),
            (9, 11, 25, 14, 312),
            (13, 17, 72, 18, 548),
            (16, 7, 37, 12, 228),
            (234, 219, 364, 343, 436, 458),
        ),
        (
            "anchor_rode_length",
            (
                "Add bow height to the scoped depth",
                "Apply scope to the full drop from the bow",
            ),
            (
                lambda scope, bow, depth: depth * scope + bow,
                lambda scope, bow, depth: (depth + bow) * scope,
            ),
            (7, 3, 24),
            (5, 2, 9),
            (6, 4, 13),
            (171, 189, 47, 55, 82, 102),
        ),
        # Transit
        (
            "commuter_fare",
            ("Apply a daily fare cap", "Cap the total at the pass price"),
            (
                lambda days, rides, fare, daily, ticket: (
                    days * min(rides * fare, daily)
                ),
                lambda days, rides, fare, daily, ticket: min(
                    days * rides * fare, ticket
                ),
            ),
            (2, 2, 125, 480, 708),
            (4, 3, 165, 420, 872),
            (5, 6, 142, 515, 925),
            (500, 500, 1680, 872, 2575, 925),
        ),
        (
            "transfer_minutes_left",
            ("Allow for walking and screening", "Allow for the shuttle ride and wait"),
            (
                lambda gap, walk, check, ride, wait: gap - walk - check,
                lambda gap, walk, check, ride, wait: gap - ride - wait,
            ),
            (38, 7, 6, 12, 8),
            (44, 12, 3, 6, 9),
            (26, 14, 8, 9, 5),
            (25, 18, 29, 29, 4, 12),
        ),
        (
            "peak_bus_count",
            ("Maintain the scheduled headway", "Carry the waiting passengers"),
            (
                lambda cycle, headway, queue, seats: (cycle + headway - 1) // headway,
                lambda cycle, headway, queue, seats: (queue + seats - 1) // seats,
            ),
            (53, 8, 401, 43),
            (78, 14, 362, 47),
            (116, 9, 284, 56),
            (7, 10, 6, 8, 13, 6),
        ),
        (
            "turnstile_throughput",
            ("Close one lane during repairs", "Close all lanes during repairs"),
            (
                lambda lanes, minutes, outage, rate: (lanes * minutes - outage) * rate,
                lambda lanes, minutes, outage, rate: lanes * (minutes - outage) * rate,
            ),
            (7, 42, 9, 28),
            (12, 24, 4, 19),
            (5, 73, 18, 32),
            (7980, 6468, 5396, 4560, 11104, 8800),
        ),
        # Timetabling
        (
            "last_lesson_end",
            (
                "Take long breaks between lesson pairs",
                "Take a short break between lessons",
            ),
            (
                lambda start, count, length, long, short: (
                    start + count * length + ((count - 1) // 2) * long
                ),
                lambda start, count, length, long, short: (
                    start + count * length + (count - 1) * short
                ),
            ),
            (505, 5, 37, 14, 7),
            (482, 6, 45, 12, 6),
            (549, 7, 34, 19, 8),
            (718, 718, 776, 782, 844, 835),
        ),
        (
            "exam_sittings",
            (
                "Schedule candidates in the main hall",
                "Use all seminar rooms concurrently",
            ),
            (
                lambda hall, rooms, desks, count: (count + hall - 1) // hall,
                lambda hall, rooms, desks, count: (
                    (count + rooms * desks - 1) // (rooms * desks)
                ),
            ),
            (41, 3, 16, 134),
            (27, 4, 6, 71),
            (63, 5, 14, 257),
            (4, 3, 3, 3, 5, 4),
        ),
        (
            "rehearsal_start",
            (
                "Work back from curtain time with a reset",
                "Begin after cast call and warmup",
            ),
            (
                lambda run, reset, curtain, call, warmup: curtain - run - reset,
                lambda run, reset, curtain, call, warmup: call + warmup,
            ),
            (94, 13, 823, 695, 31),
            (78, 21, 699, 583, 24),
            (83, 9, 912, 766, 18),
            (716, 726, 600, 607, 820, 784),
        ),
        (
            "lab_sessions",
            ("Clean only between labs", "Include final cleanup in the booking"),
            (
                lambda lab, window, clean: (window + clean) // (lab + clean),
                lambda lab, window, clean: window // (lab + clean),
            ),
            (52, 177, 8),
            (43, 251, 9),
            (61, 403, 7),
            (3, 2, 5, 4, 6, 5),
        ),
        # Textiles
        (
            "panel_cut_width",
            (
                "Add hems after shrinkage allowance",
                "Include both hems in shrinkage allowance",
            ),
            (
                lambda width, hem, pct: width + (width * pct + 99) // 100 + 2 * hem,
                lambda width, hem, pct: ((width + 2 * hem) * (100 + pct) + 99) // 100,
            ),
            (93, 3, 7),
            (182, 6, 9),
            (64, 8, 13),
            (106, 106, 211, 212, 89, 91),
        ),
        (
            "fabric_piece_yield",
            ("Align piece length with the warp", "Align piece length with the weft"),
            (
                lambda length, width, roll, span: (roll // length) * (span // width),
                lambda length, width, roll, span: (roll // width) * (span // length),
            ),
            (59, 34, 364, 149),
            (58, 33, 341, 148),
            (37, 59, 293, 151),
            (24, 20, 20, 20, 14, 16),
        ),
        (
            "warp_thread_count",
            (
                "Use the target thread density",
                "Add selvage ends to full pattern repeats",
            ),
            (
                lambda density, width, repeats, ends, edge: width * density,
                lambda density, width, repeats, ends, edge: repeats * ends + 2 * edge,
            ),
            (7, 118, 31, 24, 12),
            (12, 76, 23, 36, 8),
            (6, 143, 35, 25, 11),
            (826, 768, 912, 844, 858, 897),
        ),
        (
            "dye_mass",
            ("Dose by dry fabric weight", "Dose by wet fabric weight"),
            (
                lambda pct, absorbed, dry: dry * pct // 100,
                lambda pct, absorbed, dry: (dry + absorbed) * pct // 100,
            ),
            (4, 154, 620),
            (6, 213, 372),
            (3, 87, 845),
            (24, 30, 22, 35, 25, 27),
        ),
        # Publishing
        (
            "book_spine_microns",
            (
                "Multiply leaf count by paper caliper",
                "Use measured thickness per signature",
            ),
            (
                lambda pages, caliper, group, thickness: (pages * caliper + 1) // 2,
                lambda pages, caliper, group, thickness: (pages // group) * thickness,
            ),
            (208, 95, 16, 760),
            (288, 106, 16, 812),
            (344, 129, 8, 544),
            (9880, 9880, 15264, 14616, 22188, 23392),
        ),
        (
            "printed_folio",
            (
                "Number from a specified opening folio",
                "Restart at one after front matter",
            ),
            (
                lambda page, first, start, front: page - first + start,
                lambda page, first, start, front: page - front,
            ),
            (87, 15, 3, 8),
            (123, 9, 2, 7),
            (215, 24, 1, 18),
            (75, 79, 116, 116, 192, 197),
        ),
        (
            "royalty_cents",
            ("Pay on list price after returns", "Pay on net price for all shipments"),
            (
                lambda copies, returns, price, net, pct: (
                    (copies - returns) * price * pct // 100
                ),
                lambda copies, returns, price, net, pct: copies * net * pct // 100,
            ),
            (328, 22, 845, 684, 8),
            (542, 67, 625, 493, 11),
            (457, 121, 729, 585, 7),
            (20685, 17948, 32656, 29392, 17146, 18714),
        ),
        (
            "column_width",
            ("Place gutters between columns", "Reserve a gutter after every column"),
            (
                lambda count, gutter, width: (width - (count - 1) * gutter) // count,
                lambda count, gutter, width: width // count - gutter,
            ),
            (3, 13, 491),
            (4, 22, 687),
            (5, 11, 542),
            (155, 150, 155, 149, 99, 97),
        ),
        # Horticulture
        (
            "planting_rows",
            ("Keep a border at each end", "Keep only the entrance border"),
            (
                lambda length, border, spacing: 1 + (length - 2 * border) // spacing,
                lambda length, border, spacing: 1 + (length - border) // spacing,
            ),
            (245, 7, 25),
            (361, 18, 28),
            (129, 9, 24),
            (10, 10, 12, 13, 5, 6),
        ),
        (
            "irrigation_minutes",
            ("Deliver a fixed volume per bed", "Replace evaporation over the plot"),
            (
                lambda beds, target, area, loss, rate: (
                    (beds * target + rate - 1) // rate
                ),
                lambda beds, target, area, loss, rate: (area * loss + rate - 1) // rate,
            ),
            (14, 9, 27, 6, 7),
            (8, 12, 31, 3, 11),
            (21, 14, 52, 4, 9),
            (18, 24, 9, 9, 33, 24),
        ),
        (
            "spare_seedlings",
            (
                "Allow for the germination rate",
                "Keep a fixed number per tray after thinning",
            ),
            (
                lambda trays, cells, pct, kept, needed: (
                    trays * cells * pct // 100 - needed
                ),
                lambda trays, cells, pct, kept, needed: trays * kept - needed,
            ),
            (12, 72, 87, 65, 439),
            (29, 36, 78, 31, 640),
            (18, 54, 91, 46, 728),
            (312, 341, 174, 259, 156, 100),
        ),
        (
            "mulch_bags",
            ("Add depth to allow for settling", "Cover the bed to the specified depth"),
            (
                lambda area, depth, extra, bag: (
                    (area * (depth + extra) + bag - 1) // bag
                ),
                lambda area, depth, extra, bag: (area * depth + bag - 1) // bag,
            ),
            (37, 6, 2, 42),
            (24, 8, 3, 55),
            (68, 5, 1, 38),
            (8, 6, 5, 4, 11, 9),
        ),
        # Manufacturing
        (
            "batch_cycle_seconds",
            ("Machine one part at a time", "Machine a full fixture in each cycle"),
            (
                lambda parts, single, slots, cycle: parts * single,
                lambda parts, single, slots, cycle: (
                    ((parts + slots - 1) // slots) * cycle
                ),
            ),
            (72, 11, 6, 66),
            (45, 13, 4, 51),
            (116, 12, 8, 82),
            (792, 792, 585, 612, 1392, 1230),
        ),
        (
            "usable_bar_length",
            ("Trim both ends of the bar", "Deduct blade kerf for each cut"),
            (
                lambda trim, raw, cuts, kerf: raw - 2 * trim,
                lambda trim, raw, cuts, kerf: raw - cuts * kerf,
            ),
            (8, 857, 7, 3),
            (12, 627, 8, 3),
            (9, 736, 11, 2),
            (841, 836, 603, 603, 718, 714),
        ),
        (
            "inspection_sample",
            ("Inspect a percentage of the lot", "Inspect a fixed number per pallet"),
            (
                lambda pallets, sample, pct, units: (units * pct + 99) // 100,
                lambda pallets, sample, pct, units: pallets * sample,
            ),
            (9, 3, 6, 348),
            (12, 4, 4, 734),
            (11, 3, 7, 523),
            (21, 27, 30, 48, 37, 33),
        ),
        (
            "casting_yield",
            ("Discard all rejected castings", "Recover some rejects by rework"),
            (
                lambda shots, molds, loss, repair: (
                    shots * molds - shots * molds * loss // 100
                ),
                lambda shots, molds, loss, repair: (
                    shots * molds
                    - shots * molds * loss // 100
                    + shots * molds * loss // 100 * repair // 100
                ),
            ),
            (117, 4, 8, 34),
            (41, 7, 12, 65),
            (302, 3, 5, 27),
            (431, 443, 253, 275, 861, 873),
        ),
    )
