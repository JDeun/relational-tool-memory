"""Paired arithmetic rules for field and industrial tasks."""


def pairs():
    """Return each topic, purposes, rules, three observations, and expected values."""
    return (
        # Logistics
        (
            "carton_allowance",
            (
                "Add one spare carton per pallet.",
                "Allow a percentage of extra cartons, rounded up.",
            ),
            (
                lambda n, pallets, pct: n + pallets,
                lambda n, pallets, pct: n + (n * pct + 99) // 100,
            ),
            (103, 6, 5),
            (111, 7, 4),
            (106, 5, 6),
            (109, 109, 118, 116, 111, 113),
        ),
        (
            "trailer_capacity",
            (
                "Count slots after leaving a gap in each lane.",
                "Count slots after reserving a fixed block.",
            ),
            (
                lambda slots, block, lanes, gap: slots - lanes * gap,
                lambda slots, block, lanes, gap: slots - block,
            ),
            (107, 10, 4, 2),
            (112, 12, 6, 2),
            (104, 7, 5, 1),
            (99, 97, 100, 100, 99, 97),
        ),
        (
            "pallet_runs",
            (
                "Round up trips by forklift capacity.",
                "Schedule a fixed number of runs per dock.",
            ),
            (
                lambda n, lift, docks, runs: (n + lift - 1) // lift,
                lambda n, lift, docks, runs: docks * runs,
            ),
            (110, 3, 6, 5),
            (105, 4, 5, 6),
            (114, 4, 4, 8),
            (37, 30, 27, 30, 29, 32),
        ),
        (
            "crate_tare",
            (
                "Charge tare per crate plus one cover.",
                "Charge tare for each full or partial rack.",
            ),
            (
                lambda n, tare, cover, size, frame: n * tare + cover,
                lambda n, tare, cover, size, frame: ((n + size - 1) // size) * frame,
            ),
            (109, 3, 8, 10, 28),
            (113, 2, 6, 9, 20),
            (108, 2, 5, 12, 24),
            (335, 308, 232, 260, 221, 216),
        ),
        # Irrigation
        (
            "drip_water",
            (
                "Use a water quota per plant.",
                "Run a shared pump at constant flow for the allotted minutes.",
            ),
            (
                lambda plants, quota, flow, minutes: plants * quota,
                lambda plants, quota, flow, minutes: flow * minutes,
            ),
            (120, 3, 24, 15),
            (125, 4, 30, 15),
            (118, 3, 20, 16),
            (360, 360, 500, 450, 354, 320),
        ),
        (
            "tank_drawdown",
            (
                "Subtract a fixed reserve from the tank volume.",
                "Keep a whole-litre percentage reserve rounded down.",
            ),
            (
                lambda litres, reserve, pct: litres - reserve,
                lambda litres, reserve, pct: litres - litres * pct // 100,
            ),
            (122, 10, 12),
            (115, 11, 10),
            (123, 16, 10),
            (112, 108, 104, 104, 107, 111),
        ),
        (
            "bed_moisture",
            (
                "Estimate water after rainfall and evaporation.",
                "Estimate water after a scheduled proportional refill.",
            ),
            (
                lambda start, rain, loss, pct: start + rain - loss,
                lambda start, rain, loss, pct: start * (100 + pct) // 100,
            ),
            (117, 15, 5, 12),
            (126, 24, 6, 9),
            (119, 20, 4, 10),
            (127, 131, 144, 137, 135, 130),
        ),
        (
            "sprinkler_time",
            (
                "Round up watering minutes and add line priming time.",
                "Budget minutes per zone including setup.",
            ),
            (
                lambda litres, rate, prime, zones, cycle: (
                    (litres + rate - 1) // rate + prime
                ),
                lambda litres, rate, prime, zones, cycle: zones * cycle,
            ),
            (124, 6, 4, 5, 6),
            (121, 4, 3, 6, 5),
            (116, 5, 2, 4, 7),
            (25, 30, 34, 30, 26, 28),
        ),
        # Fabrication
        (
            "panel_trim",
            (
                "Trim both ends by the same margin.",
                "Deduct the two specified end cuts.",
            ),
            (
                lambda span, margin, left, right: span - 2 * margin,
                lambda span, margin, left, right: span - left - right,
            ),
            (135, 6, 4, 8),
            (132, 5, 3, 4),
            (128, 4, 3, 7),
            (123, 123, 122, 125, 120, 118),
        ),
        (
            "bar_blanks",
            (
                "Count blanks after salvaging a fixed end section.",
                "Count blanks with a saw cut after every blank.",
            ),
            (
                lambda stock, width, kerf, end: (stock - end) // width,
                lambda stock, width, kerf, end: stock // (width + kerf),
            ),
            (127, 12, 2, 6),
            (137, 10, 1, 17),
            (133, 9, 2, 5),
            (10, 9, 12, 12, 14, 12),
        ),
        (
            "sheet_area",
            (
                "Calculate usable area after trimming one long edge.",
                "Calculate usable area after punching square holes.",
            ),
            (
                lambda length, width, trim, holes, side: length * (width - trim),
                lambda length, width, trim, holes, side: (
                    length * width - holes * side**2
                ),
            ),
            (134, 40, 2, 8, 7),
            (130, 52, 3, 6, 6),
            (138, 60, 4, 5, 9),
            (5092, 4968, 6370, 6544, 7728, 7875),
        ),
        (
            "rail_stock",
            (
                "Add overlap at every joint between rail sections.",
                "Extend each end of the assembled rail.",
            ),
            (
                lambda span, parts, lap, tail: span + (parts - 1) * lap,
                lambda span, parts, lap, tail: span + 2 * tail,
            ),
            (129, 4, 2, 5),
            (136, 5, 3, 4),
            (131, 3, 4, 6),
            (135, 139, 148, 144, 139, 143),
        ),
        # Quality control
        (
            "inspection_sample",
            (
                "Inspect the first item and every nth item thereafter.",
                "Take a base sample plus one item per shift.",
            ),
            (
                lambda total, step, base, shifts: 1 + (total - 1) // step,
                lambda total, step, base, shifts: base + shifts,
            ),
            (149, 10, 12, 3),
            (140, 9, 10, 4),
            (145, 8, 15, 2),
            (15, 15, 16, 14, 19, 17),
        ),
        (
            "lot_release",
            (
                "Release every item outside the failed trays.",
                "Release items after individual rejects and destructive tests.",
            ),
            (
                lambda n, failed, size, rejects, tests: n - failed * size,
                lambda n, failed, size, rejects, tests: n - rejects - tests,
            ),
            (142, 2, 6, 8, 6),
            (147, 3, 5, 10, 5),
            (139, 4, 4, 7, 5),
            (130, 128, 132, 132, 123, 127),
        ),
        (
            "calibration_offset",
            (
                "Apply a signed correction from the reference and gauge readings.",
                "Correct the reading using a whole-number scale ratio.",
            ),
            (
                lambda value, reference, gauge, top, bottom: value + reference - gauge,
                lambda value, reference, gauge, top, bottom: value * top // bottom,
            ),
            (146, 100, 96, 51, 50),
            (141, 80, 83, 99, 100),
            (144, 100, 99, 52, 51),
            (150, 148, 138, 139, 145, 146),
        ),
        (
            "retest_minutes",
            (
                "Budget sequential retest minutes on a single bench.",
                "Budget parallel retest rounds with a longer cycle.",
            ),
            (
                lambda items, test, benches, cycle: items * test,
                lambda items, test, benches, cycle: (
                    ((items + benches - 1) // benches) * cycle
                ),
            ),
            (150, 3, 4, 11),
            (143, 2, 3, 7),
            (148, 4, 5, 18),
            (450, 418, 286, 336, 592, 540),
        ),
        # Surveying
        (
            "survey_stakes",
            (
                "Place stakes at regular intervals starting at zero.",
                "Place stakes at both ends and the planned interior stations.",
            ),
            (
                lambda run, pitch, inside: run // pitch + 1,
                lambda run, pitch, inside: inside + 2,
            ),
            (156, 12, 12),
            (161, 14, 11),
            (154, 10, 12),
            (14, 14, 12, 13, 16, 14),
        ),
        (
            "transect_length",
            (
                "Count forward and return passes of the main line.",
                "Count a single pass plus all side traverses.",
            ),
            (
                lambda line, pairs, sides, width: 2 * line * pairs,
                lambda line, pairs, sides, width: line + sides * width,
            ),
            (152, 1, 7, 24),
            (160, 1, 8, 20),
            (158, 2, 10, 50),
            (304, 320, 320, 320, 632, 658),
        ),
        (
            "plot_boundary",
            (
                "Measure fence for a rectangular plot minus gate openings.",
                "Measure two long sides and one end line.",
            ),
            (
                lambda length, width, gates, gap, end: (
                    2 * (length + width) - gates * gap
                ),
                lambda length, width, gates, gap, end: 2 * length + end,
            ),
            (155, 30, 2, 4, 46),
            (162, 24, 3, 5, 40),
            (151, 28, 2, 6, 48),
            (362, 356, 357, 364, 346, 350),
        ),
        (
            "field_elevation",
            (
                "Average the benchmark with a second elevation, rounded down.",
                "Calculate elevation from backsight and foresight.",
            ),
            (
                lambda mark, back, fore, other: (mark + other) // 2,
                lambda mark, back, fore, other: mark + back - fore,
            ),
            (159, 7, 9, 158),
            (153, 9, 5, 157),
            (157, 10, 8, 164),
            (158, 157, 155, 157, 160, 159),
        ),
        # Power systems
        (
            "lighting_load",
            (
                "Sum fixture loads and controller standby watts.",
                "Use a circuit allowance per lighting bank.",
            ),
            (
                lambda count, watts, idle, banks, budget: count * watts + idle,
                lambda count, watts, idle, banks, budget: banks * budget,
            ),
            (169, 10, 10, 5, 340),
            (163, 9, 8, 6, 265),
            (172, 12, 15, 7, 315),
            (1700, 1700, 1475, 1590, 2079, 2205),
        ),
        (
            "battery_runtime",
            (
                "Estimate whole hours using the usable charge percentage.",
                "Estimate whole hours after setting aside a backup charge.",
            ),
            (
                lambda charge, pct, draw, backup: charge * pct // (100 * draw),
                lambda charge, pct, draw, backup: (charge - backup) // draw,
            ),
            (174, 85, 8, 17),
            (165, 80, 6, 33),
            (170, 90, 5, 28),
            (18, 19, 22, 22, 30, 28),
        ),
        (
            "solar_yield",
            (
                "Discount daily output by a loss percentage.",
                "Deduct fixed losses from each generating hour.",
            ),
            (
                lambda watts, hours, pct, loss: watts * hours * (100 - pct) // 100,
                lambda watts, hours, pct, loss: (watts - loss) * hours,
            ),
            (168, 6, 10, 14),
            (173, 5, 12, 24),
            (164, 7, 8, 17),
            (907, 924, 761, 745, 1056, 1029),
        ),
        (
            "load_limit",
            (
                "Use the smaller of two feeder ratings.",
                "Derate the main feeder by a fixed number of amps.",
            ),
            (
                lambda main, branch, reserve: min(main, branch),
                lambda main, branch, reserve: main - reserve,
            ),
            (166, 147, 10),
            (171, 158, 20),
            (167, 150, 15),
            (147, 156, 158, 151, 150, 152),
        ),
        # Harvesting
        (
            "harvest_mass",
            (
                "Multiply basket count by net weight per basket.",
                "Subtract total packaging tare from the scale reading.",
            ),
            (
                lambda baskets, net, scale, tare: baskets * net,
                lambda baskets, net, scale, tare: scale - tare,
            ),
            (180, 4, 810, 90),
            (183, 6, 1170, 105),
            (176, 5, 980, 88),
            (720, 720, 1098, 1065, 880, 892),
        ),
        (
            "grain_bags",
            (
                "Round up to whole bags before adding one spare.",
                "Add a fixed number of spare bags to the full bag count.",
            ),
            (
                lambda kg, size, spare: (kg + size - 1) // size + 1,
                lambda kg, size, spare: kg // size + spare,
            ),
            (185, 20, 3),
            (179, 25, 2),
            (182, 22, 4),
            (11, 12, 9, 9, 10, 12),
        ),
        (
            "seedling_yield",
            (
                "Estimate survivors from average viable starts per tray.",
                "Deduct damaged starts from the full tray count.",
            ),
            (
                lambda trays, cells, damaged, viable: trays * viable,
                lambda trays, cells, damaged, viable: trays * cells - damaged,
            ),
            (181, 24, 200, 22),
            (175, 20, 420, 18),
            (186, 30, 245, 29),
            (3982, 4144, 3150, 3080, 5394, 5335),
        ),
        (
            "orchard_labor",
            (
                "Budget picker minutes per tree plus a shared break.",
                "Budget an eight-hour shift per picker plus ten minutes per cart.",
            ),
            (
                lambda trees, pace, rest, pickers, carts: trees * pace + rest,
                lambda trees, pace, rest, pickers, carts: pickers * 480 + carts * 10,
            ),
            (178, 9, 60, 3, 15),
            (184, 10, 75, 4, 9),
            (177, 12, 90, 4, 16),
            (1662, 1590, 1915, 2010, 2214, 2080),
        ),
        # Road maintenance
        (
            "road_patch",
            (
                "Measure area for equal rectangular patches.",
                "Measure area for the entire lane strip.",
            ),
            (
                lambda run, width, patches, length, breadth: patches * length * breadth,
                lambda run, width, patches, length, breadth: run * width,
            ),
            (192, 3, 16, 12, 3),
            (197, 4, 15, 12, 4),
            (189, 3, 20, 9, 3),
            (576, 576, 720, 788, 540, 567),
        ),
        (
            "line_paint",
            (
                "Cover solid stripes for the entire road length.",
                "Count painted metres for dashed stripes in complete cycles.",
            ),
            (
                lambda run, solid, dashed, dash, gap: run * solid,
                lambda run, solid, dashed, dash, gap: (
                    (run // (dash + gap)) * dash * dashed
                ),
            ),
            (191, 1, 3, 4, 5),
            (196, 1, 2, 7, 7),
            (188, 2, 3, 4, 4),
            (191, 252, 196, 196, 376, 276),
        ),
        (
            "salt_dispatch",
            (
                "Order bags by area coverage rounded up.",
                "Allocate bags per route and add one spare bag in total.",
            ),
            (
                lambda metres, width, coverage, routes, quota: (
                    (metres * width + coverage - 1) // coverage
                ),
                lambda metres, width, coverage, routes, quota: routes * quota + 1,
            ),
            (194, 6, 90, 4, 4),
            (187, 8, 80, 5, 3),
            (198, 7, 95, 3, 4),
            (13, 17, 19, 16, 15, 13),
        ),
        (
            "sweeper_minutes",
            (
                "Allow travel time for all passes rounded up plus turnaround time between passes.",
                "Use a fixed allowance per pass including turns.",
            ),
            (
                lambda run, speed, passes, turn, slot: (
                    (run * passes + speed - 1) // speed + (passes - 1) * turn
                ),
                lambda run, speed, passes, turn, slot: passes * slot,
            ),
            (195, 50, 4, 2, 6),
            (190, 40, 3, 3, 6),
            (193, 45, 5, 1, 6),
            (22, 24, 21, 18, 26, 30),
        ),
    )
