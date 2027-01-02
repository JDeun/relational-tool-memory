"""Paired integer calculations for eight craft and engineering fields."""


def pairs():
    """Return the cases in field order with paired outputs for H, P and Q."""
    return (
        # Embroidery
        (
            "border_stitch_count",
            (
                "Count stitches with one overlap per motif join and one turn at each end.",
                "Count stitches when each motif drops the overlap and adds its own turn.",
            ),
            (
                lambda motifs, stitches, overlap, turn: (
                    motifs * stitches - (motifs - 1) * overlap + 2 * turn
                ),
                lambda motifs, stitches, overlap, turn: (
                    motifs * (stitches - overlap + turn)
                ),
            ),
            (4, 58, 4, 2),
            (11, 102, 11, 2),
            (5, 82, 9, 5),
            (224, 224, 1016, 1023, 384, 390),
        ),
        (
            "floss_cut_length",
            (
                "Measure floss for one span per run with a trim per run and per color.",
                "Measure floss for all runs plus one sample span per color and two end trims.",
            ),
            (
                lambda runs, span, trim, colors: runs * (span + trim) + colors * trim,
                lambda runs, span, trim, colors: (runs + colors) * span + 2 * trim,
            ),
            (15, 45, 9, 5),
            (11, 33, 6, 2),
            (11, 29, 5, 5),
            (855, 918, 441, 441, 399, 474),
        ),
        (
            "embroidery_blank_yield",
            (
                "Count whole blanks with width across the roll, adding a hem only to the width.",
                "Count whole blanks with height across the roll, adding a hem only to the height.",
            ),
            (
                lambda roll, length, width, height, hem: (
                    (roll // (width + hem)) * (length // height)
                ),
                lambda roll, length, width, height, hem: (
                    (roll // (height + hem)) * (length // width)
                ),
            ),
            (81, 317, 19, 47, 2),
            (113, 296, 27, 15, 1),
            (112, 283, 31, 16, 3),
            (18, 16, 76, 70, 51, 45),
        ),
        (
            "tassel_thread_bill",
            (
                "Price all tassel strands plus a handling fee per tassel.",
                "Price the strands with one extra tassel for testing and a single handling fee.",
            ),
            (
                lambda tassels, strands, price, fee: tassels * (strands * price + fee),
                lambda tassels, strands, price, fee: (
                    (tassels + 1) * strands * price + fee
                ),
            ),
            (17, 10, 9, 57),
            (16, 11, 2, 60),
            (11, 9, 2, 59),
            (2499, 1677, 1312, 434, 847, 275),
        ),
        # Theaters
        (
            "stalls_capacity",
            (
                "Count public seats after removing aisle spaces in every row and one reserved block.",
                "Count public seats after reserving a block per row and clearing two aisle blocks.",
            ),
            (
                lambda rows, seats, aisle, reserved: rows * (seats - aisle) - reserved,
                lambda rows, seats, aisle, reserved: (
                    rows * (seats - reserved) - 2 * aisle
                ),
            ),
            (4, 45, 3, 2),
            (20, 25, 5, 4),
            (10, 30, 4, 6),
            (166, 166, 396, 410, 254, 232),
        ),
        (
            "matinee_runtime",
            (
                "Time equal acts with a scene change between acts and one interval.",
                "Time equal acts with an interval between acts and a single scene change.",
            ),
            (
                lambda acts, minutes, change, break_time: (
                    acts * minutes + (acts - 1) * change + break_time
                ),
                lambda acts, minutes, change, break_time: (
                    acts * minutes + (acts - 1) * break_time + change
                ),
            ),
            (4, 31, 4, 17),
            (4, 22, 12, 12),
            (6, 31, 4, 16),
            (153, 179, 136, 136, 222, 270),
        ),
        (
            "fly_rail_load",
            (
                "Total the lines for bars holding two drops each, sizing partial pairs as full.",
                "Count lines for the pooled load of all drops, including one bar per drop.",
            ),
            (
                lambda drops, cloth, bar, limit: (
                    ((drops + 1) // 2) * ((2 * cloth + bar + limit - 1) // limit)
                ),
                lambda drops, cloth, bar, limit: (
                    (drops * (cloth + bar) + limit - 1) // limit
                ),
            ),
            (12, 15, 26, 67),
            (13, 27, 10, 90),
            (6, 50, 11, 57),
            (6, 8, 7, 6, 6, 7),
        ),
        (
            "usher_call",
            (
                "Take the larger of a lead team per door and one usher per started guest group.",
                "Count one usher per door, one lead team and one extra usher per two full guest groups.",
            ),
            (
                lambda guests, doors, capacity, leads: max(
                    doors * leads, (guests + capacity - 1) // capacity
                ),
                lambda guests, doors, capacity, leads: (
                    doors + leads + guests // (2 * capacity)
                ),
            ),
            (146, 5, 60, 1),
            (421, 2, 63, 4),
            (177, 6, 76, 2),
            (5, 7, 8, 9, 12, 9),
        ),
        # Ice sculpture
        (
            "pedestal_ice_volume",
            (
                "Measure a square ice pedestal with a rim added along two adjacent sides.",
                "Measure the original square footprint with four rim thicknesses added to its height.",
            ),
            (
                lambda side, height, rim: (side + rim) ** 2 * height,
                lambda side, height, rim: side**2 * (height + 4 * rim),
            ),
            (12, 18, 8),
            (16, 47, 1),
            (11, 45, 7),
            (7200, 7200, 13583, 13056, 14580, 8833),
        ),
        (
            "block_chilling_time",
            (
                "Freeze one block per rack in parallel rounds, then temper all blocks together.",
                "Time one freeze plus a tempering interval for each rack and each block.",
            ),
            (
                lambda blocks, racks, freeze, temper: (
                    ((blocks + racks - 1) // racks) * freeze + temper
                ),
                lambda blocks, racks, freeze, temper: (
                    freeze + (blocks + racks) * temper
                ),
            ),
            (5, 4, 31, 11),
            (15, 2, 16, 7),
            (18, 2, 27, 8),
            (73, 130, 135, 135, 251, 187),
        ),
        (
            "sculpture_melt_loss",
            (
                "Estimate loss over the exposed area after sealing part of the surface.",
                "Allow an hour of full shielding, then full exposure, plus one loss unit per sealed unit.",
            ),
            (
                lambda area, hours, rate, sealed: (area - sealed) * hours * rate,
                lambda area, hours, rate, sealed: area * (hours - 1) * rate + sealed,
            ),
            (63, 6, 5, 7),
            (19, 8, 3, 8),
            (58, 8, 2, 7),
            (1680, 1582, 264, 407, 816, 819),
        ),
        (
            "ice_chain_cuts",
            (
                "Find waste from one lengthwise cut and a crosscut through the remaining width.",
                "Find waste from two full crosscuts followed by planing the remaining top face.",
            ),
            (
                lambda length, width, depth, kerf: (
                    kerf * depth * (length + width - kerf)
                ),
                lambda length, width, depth, kerf: (
                    kerf * width * (2 * depth + length - 2 * kerf)
                ),
            ),
            (49, 24, 10, 1),
            (68, 20, 41, 5),
            (97, 47, 33, 1),
            (720, 1608, 17015, 14000, 4719, 7567),
        ),
        # Screenprinting
        (
            "screen_mesh_area",
            (
                "Size mesh with four margins and one grip strip across the padded width.",
                "Size mesh with double margins on both sides and a grip strip at the top and bottom.",
            ),
            (
                lambda width, height, margin, grip: (
                    (width + 2 * margin) * (height + 2 * margin + grip)
                ),
                lambda width, height, margin, grip: (
                    (width + 4 * margin) * (height + 2 * grip)
                ),
            ),
            (60, 32, 6, 5),
            (22, 56, 8, 10),
            (70, 60, 8, 3),
            (3528, 3528, 3116, 4104, 6794, 6732),
        ),
        (
            "ink_mix_volume",
            (
                "Mix ink for every layer of every print plus one waste allowance per layer.",
                "Mix one extra dose per print on top of all layers plus a single waste allowance.",
            ),
            (
                lambda prints, layers, dose, waste: layers * (prints * dose + waste),
                lambda prints, layers, dose, waste: (
                    prints * (layers + 1) * dose + waste
                ),
            ),
            (130, 6, 2, 55),
            (21, 4, 2, 14),
            (139, 4, 9, 38),
            (1890, 1875, 224, 224, 5156, 6293),
        ),
        (
            "squeegee_travel",
            (
                "Measure travel for all pulls with clearance at both ends of every stroke.",
                "Add a full return stroke per job and clearance between jobs to the plain pulls.",
            ),
            (
                lambda jobs, pulls, stroke, clearance: (
                    jobs * pulls * (stroke + 2 * clearance)
                ),
                lambda jobs, pulls, stroke, clearance: (
                    jobs * (pulls + 1) * stroke + (jobs - 1) * clearance
                ),
            ),
            (2, 21, 50, 14),
            (5, 20, 20, 5),
            (7, 6, 58, 5),
            (3276, 2214, 3000, 2120, 2856, 2872),
        ),
        (
            "curing_tunnel_time",
            (
                "Time one transit plus a spacing delay for each additional full or partial row.",
                "Time two transits plus one spacing per started group of twice the lane count.",
            ),
            (
                lambda shirts, lanes, transit, spacing: (
                    transit + ((shirts - 1) // lanes) * spacing
                ),
                lambda shirts, lanes, transit, spacing: (
                    2 * transit + ((shirts + 2 * lanes - 1) // (2 * lanes)) * spacing
                ),
            ),
            (10, 4, 39, 16),
            (23, 2, 40, 22),
            (46, 3, 57, 23),
            (71, 110, 282, 212, 402, 298),
        ),
        # Aqueduct models
        (
            "model_span_length",
            (
                "Find the model length including internal piers and an abutment on each end.",
                "Find length with a pier on each boundary plus a shared abutment allowance.",
            ),
            (
                lambda arches, opening, pier, abutment: (
                    arches * opening + (arches - 1) * pier + 2 * abutment
                ),
                lambda arches, opening, pier, abutment: (
                    arches * opening + (arches + 1) * pier + abutment
                ),
            ),
            (13, 17, 8, 16),
            (11, 15, 3, 10),
            (12, 13, 3, 18),
            (349, 349, 215, 211, 225, 213),
        ),
        (
            "flume_capacity",
            (
                "Measure flume volume after lining both side walls along the span.",
                "Measure flume volume after laying one lining layer on the bed.",
            ),
            (
                lambda span, width, depth, lining: span * (width - 2 * lining) * depth,
                lambda span, width, depth, lining: span * width * (depth - lining),
            ),
            (116, 43, 12, 2),
            (99, 40, 20, 3),
            (181, 25, 10, 1),
            (54288, 49880, 67320, 67320, 41630, 40725),
        ),
        (
            "arch_stone_order",
            (
                "Count packs for all arches with spare stones set aside for each arch.",
                "Order whole packs for each arch and round shared spares up to whole packs.",
            ),
            (
                lambda arches, stones, pack, spares: (
                    (arches * (stones + spares) + pack - 1) // pack
                ),
                lambda arches, stones, pack, spares: (
                    arches * ((stones + pack - 1) // pack) + (spares + pack - 1) // pack
                ),
            ),
            (6, 16, 12, 6),
            (15, 7, 18, 9),
            (15, 9, 20, 6),
            (11, 13, 14, 16, 12, 16),
        ),
        (
            "aqueduct_test_flow",
            (
                "Compute delivered volume with a steady loss per section per minute.",
                "Compute volume after a minute of priming and a one-time loss per section.",
            ),
            (
                lambda inlet, loss, sections, minutes: (
                    (inlet - sections * loss) * minutes
                ),
                lambda inlet, loss, sections, minutes: (
                    inlet * (minutes - 1) - sections * loss
                ),
            ),
            (448, 5, 9, 11),
            (376, 8, 2, 42),
            (489, 11, 11, 15),
            (4433, 4435, 15120, 15400, 5520, 6725),
        ),
        # Kite flying
        (
            "bridle_cord_length",
            (
                "Cut bridle arms with a knot allowance at each end and one shared tail.",
                "Cut each arm with its own tail, then allow two knots at the junction.",
            ),
            (
                lambda arms, span, knot, tail: arms * (span + 2 * knot) + tail,
                lambda arms, span, knot, tail: arms * (span + tail) + 2 * knot,
            ),
            (11, 74, 11, 22),
            (4, 60, 4, 26),
            (7, 54, 11, 16),
            (1078, 1078, 298, 352, 548, 512),
        ),
        (
            "kite_sail_area",
            (
                "Find whole area units of a diamond sail widened by two flap widths.",
                "Find whole area units of a diamond sail lengthened by three flap widths.",
            ),
            (
                lambda width, height, flap: (width + 2 * flap) * height // 2,
                lambda width, height, flap: width * (height + 3 * flap) // 2,
            ),
            (80, 80, 3),
            (38, 57, 3),
            (29, 17, 9),
            (3440, 3560, 1254, 1254, 399, 638),
        ),
        (
            "line_reel_remainder",
            (
                "Find line left as each turn after the first adds growth to the circumference.",
                "Find line left after two core lengths per turn and one growth allowance.",
            ),
            (
                lambda distance, core, growth, turns: (
                    distance - core * turns - growth * turns * (turns - 1) // 2
                ),
                lambda distance, core, growth, turns: (
                    distance - 2 * core * turns - growth
                ),
            ),
            (860, 20, 5, 10),
            (340, 13, 1, 8),
            (614, 19, 6, 9),
            (435, 455, 208, 131, 227, 266),
        ),
        (
            "kite_train_spacing",
            (
                "Measure a train with one gap between neighbors plus a leader and trailer.",
                "Allow a leader per started pair, a gap between pairs and one trailer.",
            ),
            (
                lambda kites, gap, leader, trailer: (
                    leader + (kites - 1) * gap + trailer
                ),
                lambda kites, gap, leader, trailer: (
                    ((kites + 1) // 2) * leader + ((kites - 1) // 2) * gap + trailer
                ),
            ),
            (5, 19, 35, 25),
            (15, 24, 25, 32),
            (14, 29, 12, 21),
            (136, 168, 393, 400, 410, 279),
        ),
        # Cheese ripening
        (
            "wheel_salt_mass",
            (
                "Total salt for two faces and the rim of each wheel plus a single reserve.",
                "Total salt for two faces and a reserve per wheel plus two shared rim doses.",
            ),
            (
                lambda wheels, faces, rim, reserve: (
                    wheels * (2 * faces + rim) + reserve
                ),
                lambda wheels, faces, rim, reserve: (
                    wheels * (2 * faces + reserve) + 2 * rim
                ),
            ),
            (3, 20, 10, 5),
            (9, 10, 3, 2),
            (6, 36, 14, 6),
            (155, 155, 209, 204, 522, 496),
        ),
        (
            "aging_room_visits",
            (
                "Count complete turning intervals plus separate washes and checks.",
                "Count started intervals, pair washes with checks when possible and add two setup visits.",
            ),
            (
                lambda days, interval, washes, checks: (
                    days // interval + washes + checks
                ),
                lambda days, interval, washes, checks: (
                    (days + interval - 1) // interval + max(washes, checks) + 2
                ),
            ),
            (61, 4, 16, 2),
            (116, 10, 5, 3),
            (22, 7, 10, 9),
            (33, 34, 19, 19, 22, 16),
        ),
        (
            "rind_trim_yield",
            (
                "Measure cheese left after trimming both ends and both sides of a loaf.",
                "Measure cheese left after trimming the top and bottom of the loaf.",
            ),
            (
                lambda width, height, length, rind: (
                    (width - 2 * rind) * height * (length - 2 * rind)
                ),
                lambda width, height, length, rind: (
                    width * (height - 2 * rind) * length
                ),
            ),
            (38, 16, 33, 3),
            (36, 22, 17, 1),
            (45, 20, 20, 3),
            (13824, 12540, 11220, 12240, 10920, 12600),
        ),
        (
            "cellar_shelf_count",
            (
                "Count shelves when each batch holds its own wheels and test samples.",
                "Pool all batches of wheels and add one shelf per shared test sample.",
            ),
            (
                lambda wheels, capacity, batches, tests: (
                    batches * ((wheels + tests + capacity - 1) // capacity)
                ),
                lambda wheels, capacity, batches, tests: (
                    (batches * wheels + capacity - 1) // capacity + tests
                ),
            ),
            (6, 9, 2, 3),
            (38, 15, 10, 8),
            (9, 11, 2, 7),
            (2, 5, 40, 34, 4, 9),
        ),
        # Lighthouses
        (
            "beacon_cycle_duration",
            (
                "Time a beacon group with pauses between flashes and one dark interval.",
                "Allow a pause after every flash and half a dark interval rounded down.",
            ),
            (
                lambda flashes, light, pause, dark: (
                    flashes * light + (flashes - 1) * pause + dark
                ),
                lambda flashes, light, pause, dark: (
                    flashes * (light + pause) + dark // 2
                ),
            ),
            (7, 7, 4, 8),
            (8, 7, 1, 11),
            (5, 3, 8, 10),
            (81, 81, 74, 69, 57, 60),
        ),
        (
            "lantern_oil_draw",
            (
                "Total oil for each night with a separate warmup allowance every night.",
                "Total oil for regular hours plus one extra hour per night and a single warmup.",
            ),
            (
                lambda nights, hours, rate, warmup: nights * (hours * rate + warmup),
                lambda nights, hours, rate, warmup: (
                    nights * (hours + 1) * rate + warmup
                ),
            ),
            (10, 8, 5, 2),
            (4, 15, 6, 8),
            (11, 9, 2, 4),
            (420, 452, 392, 392, 242, 224),
        ),
        (
            "tower_climb_time",
            (
                "Time the climb with a rest at each intermediate landing.",
                "Add a second per step and rest at every second intermediate landing.",
            ),
            (
                lambda steps, pace, landing, rest: (
                    steps * pace + ((steps - 1) // landing) * rest
                ),
                lambda steps, pace, landing, rest: (
                    steps * (pace + 1) + ((steps - 1) // (2 * landing)) * rest
                ),
            ),
            (302, 3, 40, 42),
            (147, 2, 33, 32),
            (260, 1, 25, 59),
            (1200, 1334, 422, 505, 850, 815),
        ),
        (
            "lens_cleaning_minutes",
            (
                "Time parallel polishing rounds after a separate setup for each crew member.",
                "Time one setup and double polishing work split among the crew, rounding up.",
            ),
            (
                lambda panels, crew, polish, setup: (
                    crew * setup + ((panels + crew - 1) // crew) * polish
                ),
                lambda panels, crew, polish, setup: (
                    setup + (2 * panels * polish + crew - 1) // crew
                ),
            ),
            (31, 5, 7, 11),
            (12, 2, 21, 10),
            (19, 2, 11, 14),
            (104, 98, 146, 262, 138, 223),
        ),
    )
