"""Held-out paired operations on three inputs per tool, with hand-computed targets."""


def pairs():
    """Return a history, a distinct probe and a final request for each pair."""
    return (
        (
            "Physical trades",
            (
                "Cable drawn for the two wiring runs.",
                "Cable left on the reel after both runs.",
            ),
            (lambda stock, a, b: a + b, lambda stock, a, b: stock - a - b),
            (60, 14, 16),
            (82, 12, 24),
            (91, 33, 19),
            (30, 30, 36, 46, 52, 39),
        ),
        (
            "Physical trades",
            (
                "Wall area the painter needs to cover.",
                "Area the available tins of paint can cover.",
            ),
            (
                lambda width, height, tins, coverage: width * height,
                lambda width, height, tins, coverage: tins * coverage,
            ),
            (12, 9, 8, 14),
            (18, 11, 16, 11),
            (15, 10, 14, 10),
            (108, 112, 198, 176, 150, 140),
        ),
        (
            "Physical trades",
            (
                "Number of full strips cut from the roll.",
                "Length of the offcut after cutting the strips.",
            ),
            (lambda roll, strip: roll // strip, lambda roll, strip: roll % strip),
            (94, 14),
            (80, 13),
            (99, 14),
            (6, 10, 6, 2, 7, 1),
        ),
        (
            "Physical trades",
            (
                "Length difference between the longest and shortest pipes.",
                "Length of the longest pipe.",
            ),
            (lambda *pipes: max(pipes) - min(pipes), lambda *pipes: max(pipes)),
            (43, 53, 40),
            (36, 28, 57),
            (57, 33, 50),
            (13, 53, 29, 57, 24, 57),
        ),
        (
            "Manufacturing",
            (
                "Parts rejected from the morning batch.",
                "Parts rejected from the evening batch.",
            ),
            (
                lambda made1, pass1, made2, pass2: made1 - pass1,
                lambda made1, pass1, made2, pass2: made2 - pass2,
            ),
            (84, 78, 59, 53),
            (63, 57, 90, 88),
            (76, 65, 69, 53),
            (6, 6, 6, 2, 11, 16),
        ),
        (
            "Manufacturing",
            (
                "Median hourly output across three presses.",
                "Target hourly output for one press.",
            ),
            (
                lambda a, b, c, target: sorted((a, b, c))[1],
                lambda a, b, c, target: target,
            ),
            (31, 44, 39, 40),
            (44, 51, 40, 47),
            (61, 57, 33, 49),
            (39, 40, 44, 47, 57, 49),
        ),
        (
            "Manufacturing",
            (
                "Cartons needed to pack the entire batch.",
                "Cartons filled to capacity from the batch.",
            ),
            (
                lambda units, size: (units + size - 1) // size,
                lambda units, size: units // size,
            ),
            (79, 12),
            (95, 16),
            (52, 9),
            (7, 6, 6, 5, 6, 5),
        ),
        (
            "Manufacturing",
            (
                "Molded parts remaining after scrapping faulty pieces.",
                "Molded parts produced before inspection.",
            ),
            (
                lambda cycles, cavities, scrap: cycles * cavities - scrap,
                lambda cycles, cavities, scrap: cycles * cavities,
            ),
            (52, 13, 23),
            (32, 24, 37),
            (41, 18, 51),
            (653, 676, 731, 768, 687, 738),
        ),
        (
            "Vehicles",
            (
                "Outbound mileage from the odometer readings.",
                "Return mileage from the odometer readings.",
            ),
            (
                lambda start, turn, end: turn - start,
                lambda start, turn, end: end - turn,
            ),
            (17, 45, 73),
            (21, 55, 98),
            (18, 62, 87),
            (28, 28, 34, 43, 44, 25),
        ),
        (
            "Vehicles",
            (
                "Driving range with the fuel on board.",
                "Total distance of the two planned legs.",
            ),
            (
                lambda litres, efficiency, a, b: litres * efficiency,
                lambda litres, efficiency, a, b: a + b,
            ),
            (14, 10, 64, 69),
            (13, 11, 78, 73),
            (11, 12, 82, 59),
            (140, 133, 143, 151, 132, 141),
        ),
        (
            "Vehicles",
            ("Combined load on the front wheels.", "Combined load on the rear wheels."),
            (lambda fl, fr, rl, rr: fl + fr, lambda fl, fr, rl, rr: rl + rr),
            (16, 10, 14, 15),
            (18, 16, 12, 14),
            (17, 13, 11, 12),
            (26, 29, 34, 26, 30, 23),
        ),
        (
            "Vehicles",
            (
                "Mileage fee after applying the free allowance.",
                "Mileage fee at the full rate for every mile.",
            ),
            (
                lambda miles, free, rate: max(0, miles - free) * rate,
                lambda miles, free, rate: miles * rate,
            ),
            (92, 38, 12),
            (67, 26, 13),
            (83, 47, 14),
            (648, 1104, 533, 871, 504, 1162),
        ),
        (
            "Construction",
            (
                "Length of fencing around the rectangular site.",
                "Length of fencing available on site.",
            ),
            (
                lambda width, length, stock: 2 * (width + length),
                lambda width, length, stock: stock,
            ),
            (15, 23, 76),
            (21, 18, 89),
            (24, 17, 69),
            (76, 76, 78, 89, 82, 69),
        ),
        (
            "Construction",
            (
                "Bricks laid over the last two days.",
                "Bricks laid over the first two days.",
            ),
            (
                lambda day1, day2, day3: day2 + day3,
                lambda day1, day2, day3: day1 + day2,
            ),
            (38, 44, 27),
            (41, 35, 49),
            (32, 46, 61),
            (71, 82, 84, 76, 107, 78),
        ),
        (
            "Construction",
            (
                "Minimum posts for a straight railing including both ends.",
                "Minimum spans to stay within the spacing limit.",
            ),
            (
                lambda length, limit: (length + limit - 1) // limit + 1,
                lambda length, limit: (length + limit - 1) // limit,
            ),
            (89, 16),
            (71, 16),
            (91, 11),
            (7, 6, 6, 5, 10, 9),
        ),
        (
            "Construction",
            (
                "Volume inside the full rectangular formwork.",
                "Concrete volume after allowing for the service duct.",
            ),
            (
                lambda length, width, depth, duct: length * width * depth,
                lambda length, width, depth, duct: length * width * depth - duct,
            ),
            (12, 15, 4, 32),
            (13, 16, 3, 27),
            (21, 12, 5, 48),
            (720, 688, 624, 597, 1260, 1212),
        ),
        (
            "Mining",
            (
                "Estimated whole tonnes of metal from the ore grade percentage.",
                "Tonnes of metal measured at the refinery.",
            ),
            (
                lambda ore, percent, measured: ore * percent // 100,
                lambda ore, percent, measured: measured,
            ),
            (80, 35, 28),
            (94, 42, 44),
            (73, 61, 41),
            (28, 28, 39, 44, 44, 41),
        ),
        (
            "Mining",
            (
                "Hourly crushing capacity of the installed crushers.",
                "Hourly haulage capacity of the loaded trucks.",
            ),
            (
                lambda crushers, rate, trips, payload: crushers * rate,
                lambda crushers, rate, trips, payload: trips * payload,
            ),
            (16, 13, 22, 10),
            (14, 19, 15, 14),
            (23, 12, 18, 14),
            (208, 220, 266, 210, 276, 252),
        ),
        (
            "Mining",
            (
                "Median grade of the three samples.",
                "Average sample grade rounded down to a whole unit.",
            ),
            (
                lambda *grades: sorted(grades)[1],
                lambda *grades: sum(grades) // len(grades),
            ),
            (46, 61, 13),
            (64, 58, 94),
            (19, 34, 85),
            (46, 40, 64, 72, 34, 46),
        ),
        (
            "Mining",
            (
                "Combined depth of the two deepest shafts.",
                "Combined depth of the two shallowest shafts.",
            ),
            (
                lambda *shafts: sum(sorted(shafts)[-2:]),
                lambda *shafts: sum(sorted(shafts)[:2]),
            ),
            (29, 12, 33, 41),
            (34, 91, 23, 57),
            (35, 17, 42, 56),
            (74, 41, 148, 57, 98, 52),
        ),
        (
            "Shipping",
            (
                "Gross weight of the loaded crate.",
                "Maximum rated gross weight of the crate.",
            ),
            (lambda cargo, tare, limit: cargo + tare, lambda cargo, tare, limit: limit),
            (56, 18, 74),
            (46, 23, 84),
            (63, 21, 75),
            (74, 74, 69, 84, 84, 75),
        ),
        (
            "Shipping",
            (
                "Crates per layer aligned lengthwise on the pallet.",
                "Crates per layer with every crate rotated a quarter turn.",
            ),
            (
                lambda length, width, a, b: (length // a) * (width // b),
                lambda length, width, a, b: (length // b) * (width // a),
            ),
            (79, 55, 14, 11),
            (82, 65, 17, 14),
            (78, 57, 14, 11),
            (25, 21, 16, 15, 25, 28),
        ),
        (
            "Shipping",
            (
                "Billable ten-kilo blocks when weighed together.",
                "Billable ten-kilo blocks when parcels are weighed separately.",
            ),
            (
                lambda *kg: (sum(kg) + 9) // 10,
                lambda *kg: sum((x + 9) // 10 for x in kg),
            ),
            (16, 22, 31),
            (29, 37, 43),
            (51, 33, 28),
            (7, 9, 11, 12, 12, 13),
        ),
        (
            "Shipping",
            (
                "Parcels over the individual weight limit.",
                "Total excess weight across overweight parcels.",
            ),
            (
                lambda limit, *kg: sum(x > limit for x in kg),
                lambda limit, *kg: sum(max(0, x - limit) for x in kg),
            ),
            (32, 45, 22, 39),
            (44, 34, 47, 31),
            (21, 23, 33, 42),
            (2, 20, 1, 3, 3, 35),
        ),
        (
            "Furniture",
            (
                "Clear cabinet width between two side panels.",
                "Length of the shelf supplied with the cabinet.",
            ),
            (
                lambda width, side, shelf: width - 2 * side,
                lambda width, side, shelf: shelf,
            ),
            (92, 12, 68),
            (84, 14, 51),
            (78, 15, 58),
            (68, 68, 56, 51, 48, 58),
        ),
        (
            "Furniture",
            (
                "Seats available on individual chairs.",
                "Seats available on all the benches.",
            ),
            (
                lambda chairs, benches, places: chairs,
                lambda chairs, benches, places: benches * places,
            ),
            (18, 7, 3),
            (24, 5, 4),
            (39, 8, 4),
            (18, 21, 24, 20, 39, 32),
        ),
        (
            "Furniture",
            (
                "Handles needed for all drawers and doors.",
                "Hinges needed for doors with two hinges apiece.",
            ),
            (lambda drawers, doors: drawers + doors, lambda drawers, doors: 2 * doors),
            (23, 19),
            (25, 31),
            (14, 21),
            (42, 38, 56, 62, 35, 42),
        ),
        (
            "Furniture",
            (
                "Tabletop area with both leaves folded.",
                "Tabletop area with both matching end leaves open.",
            ),
            (
                lambda length, width, leaf: length * width,
                lambda length, width, leaf: (length + 2 * leaf) * width,
            ),
            (18, 11, 6),
            (24, 19, 7),
            (32, 21, 9),
            (198, 330, 456, 722, 672, 1050),
        ),
        (
            "Appliances",
            (
                "Spread of three oven temperature readings.",
                "Permitted temperature spread for this oven.",
            ),
            (
                lambda a, b, c, limit: max(a, b, c) - min(a, b, c),
                lambda a, b, c, limit: limit,
            ),
            (16, 11, 23, 12),
            (14, 17, 28, 11),
            (23, 31, 16, 17),
            (12, 12, 14, 11, 15, 17),
        ),
        (
            "Appliances",
            (
                "Total time for heating and cooling in the dryer.",
                "Time allotted by the dryer timer.",
            ),
            (lambda heat, cool, timer: heat + cool, lambda heat, cool, timer: timer),
            (31, 12, 41),
            (29, 18, 50),
            (38, 11, 61),
            (43, 41, 47, 50, 49, 61),
        ),
        (
            "Appliances",
            (
                "Unused places in the dishwasher.",
                "Places occupied across both dishwasher racks.",
            ),
            (
                lambda capacity, upper, lower: capacity - upper - lower,
                lambda capacity, upper, lower: upper + lower,
            ),
            (48, 24, 17),
            (72, 26, 34),
            (62, 13, 36),
            (7, 41, 12, 60, 13, 49),
        ),
        (
            "Appliances",
            (
                "Total area swept on two vacuum passes, counting overlap twice.",
                "Distinct floor area cleaned by the two passes.",
            ),
            (
                lambda first, second, overlap: first + second,
                lambda first, second, overlap: first + second - overlap,
            ),
            (58, 47, 21),
            (44, 53, 19),
            (72, 48, 36),
            (105, 84, 97, 78, 120, 84),
        ),
    )
