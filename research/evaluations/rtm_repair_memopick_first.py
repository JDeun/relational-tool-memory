"""Integer tool pairs with manually calculated results for four inputs each."""


def pairs():
    """Return topic, purposes, tools, history, two probes, query, and results."""
    return (
        (
            "beekeeping",
            ("Count frames in honey supers", "Count frames in brood boxes"),
            (
                lambda hives, supers, honey_frames, boxes, brood_frames: (
                    hives * supers * honey_frames
                ),
                lambda hives, supers, honey_frames, boxes, brood_frames: (
                    hives * boxes * brood_frames
                ),
            ),
            (37, 2, 9, 3, 6),
            (48, 1, 10, 2, 5),
            (51, 3, 8, 2, 10),
            (64, 1, 9, 2, 8),
            (666, 666, 480, 480, 1224, 1020, 576, 1024),
        ),
        (
            "beekeeping",
            (
                "Count full jars from harvested honey",
                "Count honey jars shipped in cases",
            ),
            (
                lambda kg, jar_grams, cases, per_case: kg * 1000 // jar_grams,
                lambda kg, jar_grams, cases, per_case: cases * per_case,
            ),
            (36, 500, 6, 12),
            (42, 250, 12, 12),
            (65, 450, 18, 8),
            (73, 375, 16, 12),
            (72, 72, 168, 144, 144, 144, 194, 192),
        ),
        (
            "beekeeping",
            (
                "Find liters of syrup left after feeding",
                "Find liters of syrup dispensed to hives",
            ),
            (
                lambda stock, hives, liters: stock - hives * liters,
                lambda stock, hives, liters: hives * liters,
            ),
            (62, 8, 5),
            (71, 6, 3),
            (44, 6, 6),
            (90, 9, 4),
            (22, 40, 53, 18, 8, 36, 54, 36),
        ),
        (
            "beekeeping",
            ("Find whole mites per thousand bees", "Find whole bees sampled per mite"),
            (
                lambda bees, mites: mites * 1000 // bees,
                lambda bees, mites: bees // mites,
            ),
            (80, 4),
            (75, 6),
            (90, 5),
            (96, 6),
            (50, 20, 80, 12, 55, 18, 62, 16),
        ),
        (
            "road_maintenance",
            (
                "Count cones needed including both endpoints",
                "Count cones available after reserving spares",
            ),
            (
                lambda meters, spacing, stock, spares: (
                    (meters + spacing - 1) // spacing + 1
                ),
                lambda meters, spacing, stock, spares: stock - spares,
            ),
            (56, 5, 16, 3),
            (79, 8, 19, 5),
            (94, 6, 24, 7),
            (82, 4, 25, 6),
            (13, 13, 11, 14, 17, 17, 22, 19),
        ),
        (
            "road_maintenance",
            (
                "Price pothole repairs after a fixed rebate",
                "Price pothole repairs after a percentage discount",
            ),
            (
                lambda price, patches, rebate, percent: price * patches - rebate,
                lambda price, patches, rebate, percent: (
                    price * patches * (100 - percent) // 100
                ),
            ),
            (60, 8, 72, 15),
            (45, 6, 54, 20),
            (53, 7, 32, 10),
            (84, 3, 22, 12),
            (408, 408, 216, 216, 339, 333, 230, 221),
        ),
        (
            "road_maintenance",
            (
                "Measure painted meters of solid stripes",
                "Measure painted meters of dashed stripes starting with paint",
            ),
            (
                lambda meters, solid, dashed, dash, gap: meters * solid,
                lambda meters, solid, dashed, dash, gap: (
                    dashed
                    * (meters // (dash + gap) * dash + min(dash, meters % (dash + gap)))
                ),
            ),
            (95, 1, 3, 4, 6),
            (91, 2, 3, 3, 6),
            (48, 1, 2, 4, 6),
            (75, 2, 4, 4, 5),
            (95, 120, 182, 93, 48, 40, 150, 140),
        ),
        (
            "road_maintenance",
            (
                "Count salt sacks needed for a route",
                "Count full salt sacks the truck can carry",
            ),
            (
                lambda km, rate, sack_kg, capacity: (
                    (km * rate + sack_kg - 1) // sack_kg
                ),
                lambda km, rate, sack_kg, capacity: capacity // sack_kg,
            ),
            (41, 26, 25, 1250),
            (84, 17, 20, 1200),
            (69, 31, 25, 2200),
            (55, 34, 30, 2100),
            (43, 50, 72, 60, 86, 88, 63, 70),
        ),
        (
            "aquariums",
            (
                "Find liters after a water change",
                "Find liters at the target fill percentage",
            ),
            (
                lambda initial, removed, added, capacity, percent: (
                    initial - removed + added
                ),
                lambda initial, removed, added, capacity, percent: (
                    capacity * percent // 100
                ),
            ),
            (52, 12, 20, 75, 80),
            (96, 22, 16, 100, 90),
            (76, 17, 9, 80, 90),
            (58, 18, 24, 85, 80),
            (60, 60, 90, 90, 68, 72, 64, 68),
        ),
        (
            "aquariums",
            (
                "Find hourly filtration in liters after flow loss",
                "Find hourly filtration in liters required for target turnover",
            ),
            (
                lambda lpm, loss, liters, turns: (lpm - loss) * 60,
                lambda lpm, loss, liters, turns: liters * turns,
            ),
            (33, 5, 240, 7),
            (39, 9, 225, 6),
            (42, 7, 420, 5),
            (44, 8, 400, 6),
            (1680, 1680, 1800, 1350, 2100, 2100, 2160, 2400),
        ),
        (
            "aquariums",
            ("Estimate fry from the hatch rate", "Count fry that fit in nursery tanks"),
            (
                lambda eggs, percent, tanks, per_tank: eggs * percent // 100,
                lambda eggs, percent, tanks, per_tank: tanks * per_tank,
            ),
            (88, 75, 3, 18),
            (43, 80, 5, 8),
            (65, 92, 4, 11),
            (76, 65, 2, 27),
            (66, 54, 34, 40, 59, 44, 49, 54),
        ),
        (
            "aquariums",
            (
                "Measure gravel bed volume in cubic centimeters",
                "Measure water volume above gravel in cubic centimeters",
            ),
            (
                lambda length, width, gravel, waterline: length * width * gravel,
                lambda length, width, gravel, waterline: (
                    length * width * (waterline - gravel)
                ),
            ),
            (40, 20, 3, 21),
            (65, 30, 4, 26),
            (45, 15, 2, 25),
            (52, 20, 5, 30),
            (2400, 14400, 7800, 42900, 1350, 15525, 5200, 26000),
        ),
        (
            "radio_broadcasts",
            (
                "Find music seconds available after news and ads",
                "Find playlist seconds from average song length",
            ),
            (
                lambda minutes, news, ads, songs, average: (minutes - news - ads) * 60,
                lambda minutes, news, ads, songs, average: songs * average,
            ),
            (60, 8, 7, 12, 225),
            (45, 6, 3, 9, 215),
            (90, 12, 8, 20, 210),
            (55, 6, 5, 14, 191),
            (2700, 2700, 2160, 1935, 4200, 4200, 2640, 2674),
        ),
        (
            "radio_broadcasts",
            (
                "Find the minute of the next scheduled bulletin",
                "Find the minute of the hour when the show ends",
            ),
            (
                lambda minute, interval, duration: (
                    ((minute // interval + 1) * interval) % 60
                ),
                lambda minute, interval, duration: (minute + duration) % 60,
            ),
            (43, 15, 2),
            (51, 5, 4),
            (48, 10, 17),
            (32, 20, 18),
            (45, 45, 55, 55, 50, 5, 40, 50),
        ),
        (
            "radio_broadcasts",
            (
                "Count ad slots sold from revenue",
                "Count ad slots that fit after the station ID",
            ),
            (
                lambda block, station_id, slot, revenue, price: revenue // price,
                lambda block, station_id, slot, revenue, price: (
                    (block - station_id) // slot
                ),
            ),
            (95, 5, 15, 640, 80),
            (75, 10, 15, 475, 95),
            (88, 10, 15, 225, 75),
            (97, 7, 10, 525, 75),
            (8, 6, 5, 4, 3, 5, 7, 9),
        ),
        (
            "radio_broadcasts",
            ("Measure raw audio in kilobytes", "Measure encoded audio in kilobytes"),
            (
                lambda seconds, khz, sample_bytes, channels, kbps: (
                    seconds * khz * sample_bytes * channels
                ),
                lambda seconds, khz, sample_bytes, channels, kbps: seconds * kbps // 8,
            ),
            (60, 48, 2, 2, 128),
            (92, 44, 2, 1, 96),
            (37, 32, 3, 1, 64),
            (85, 48, 2, 1, 192),
            (11520, 960, 8096, 1104, 3552, 296, 8160, 2040),
        ),
        (
            "ceramics",
            (
                "Count saleable mugs after firing losses",
                "Count mugs needed for orders and extras",
            ),
            (
                lambda made, broken, orders, per_order, extras: made - broken,
                lambda made, broken, orders, per_order, extras: (
                    orders * per_order + extras
                ),
            ),
            (59, 7, 6, 8, 4),
            (83, 11, 7, 10, 2),
            (48, 9, 3, 12, 6),
            (74, 8, 5, 12, 3),
            (52, 52, 72, 72, 39, 42, 66, 63),
        ),
        (
            "ceramics",
            (
                "Find length in millimeters after kiln shrinkage",
                "Find length in millimeters after trimming both ends",
            ),
            (
                lambda mm, shrink_percent, trim: mm * (100 - shrink_percent) // 100,
                lambda mm, shrink_percent, trim: mm - 2 * trim,
            ),
            (80, 10, 4),
            (91, 12, 3),
            (75, 8, 3),
            (64, 15, 4),
            (72, 72, 80, 85, 69, 69, 54, 56),
        ),
        (
            "ceramics",
            (
                "Count tiles on a shelf in the original orientation",
                "Count tiles on a shelf after a quarter turn",
            ),
            (
                lambda width, depth, tile_w, tile_d: (
                    (width // tile_w) * (depth // tile_d)
                ),
                lambda width, depth, tile_w, tile_d: (
                    (width // tile_d) * (depth // tile_w)
                ),
            ),
            (72, 50, 15, 10),
            (65, 48, 13, 9),
            (60, 44, 18, 11),
            (70, 45, 14, 9),
            (20, 21, 25, 21, 12, 10, 25, 21),
        ),
        (
            "ceramics",
            (
                "Count glaze batches supported by dry mix",
                "Count glaze batches supported by water",
            ),
            (
                lambda kg, liters, mix_grams, water_ml: kg * 1000 // mix_grams,
                lambda kg, liters, mix_grams, water_ml: liters * 1000 // water_ml,
            ),
            (45, 15, 750, 400),
            (59, 30, 850, 450),
            (37, 42, 500, 500),
            (76, 36, 600, 380),
            (60, 37, 69, 66, 74, 84, 126, 94),
        ),
        (
            "track_cycling",
            (
                "Find full laps in the race distance",
                "Count laps covered by the team's shifts",
            ),
            (
                lambda km, lap_m, riders, shifts, laps: km * 1000 // lap_m,
                lambda km, lap_m, riders, shifts, laps: riders * shifts * laps,
            ),
            (40, 250, 4, 10, 4),
            (50, 250, 4, 12, 4),
            (60, 200, 3, 20, 5),
            (44, 250, 4, 11, 3),
            (160, 160, 200, 192, 300, 300, 176, 132),
        ),
        (
            "track_cycling",
            (
                "Add a penalty to lap time in tenths of a second",
                "Find target lap time in tenths from speed",
            ),
            (
                lambda kph, lap_m, tenths, penalty: tenths + penalty,
                lambda kph, lap_m, tenths, penalty: 36 * lap_m // kph,
            ),
            (60, 250, 145, 5),
            (45, 250, 198, 2),
            (54, 250, 166, 4),
            (72, 200, 94, 3),
            (150, 150, 200, 200, 170, 166, 97, 100),
        ),
        (
            "track_cycling",
            (
                "Find maximum points from five-point intermediate sprints",
                "Score net laps gained at twenty points each",
            ),
            (
                lambda laps, interval, gained, lost: (laps - 1) // interval * 5,
                lambda laps, interval, gained, lost: (gained - lost) * 20,
            ),
            (80, 10, 2, 1),
            (60, 10, 3, 1),
            (96, 8, 3, 2),
            (50, 10, 4, 2),
            (35, 20, 25, 40, 55, 20, 20, 40),
        ),
        (
            "track_cycling",
            (
                "Find wheel rpm with the current sprocket",
                "Find wheel rpm with the replacement sprocket",
            ),
            (
                lambda cadence, chainring, current, replacement: (
                    cadence * chainring // current
                ),
                lambda cadence, chainring, current, replacement: (
                    cadence * chainring // replacement
                ),
            ),
            (86, 50, 15, 13),
            (92, 52, 14, 16),
            (95, 48, 16, 15),
            (88, 54, 16, 14),
            (286, 330, 341, 299, 285, 304, 297, 339),
        ),
        (
            "space_exhibits",
            (
                "Find a scale rocket's height in centimeters",
                "Find display clearance above the plinth in centimeters",
            ),
            (
                lambda rocket_m, scale, case_cm, plinth_cm: rocket_m * 100 // scale,
                lambda rocket_m, scale, case_cm, plinth_cm: case_cm - plinth_cm,
            ),
            (72, 40, 215, 35),
            (98, 50, 221, 25),
            (55, 30, 200, 30),
            (48, 25, 240, 26),
            (180, 180, 196, 196, 183, 170, 192, 214),
        ),
        (
            "space_exhibits",
            (
                "Count planetarium guests including walk-ins",
                "Count usable planetarium seats after closures",
            ),
            (
                lambda bookings, walk_ins, rows, seats, closed: bookings + walk_ins,
                lambda bookings, walk_ins, rows, seats, closed: rows * seats - closed,
            ),
            (89, 3, 8, 12, 4),
            (73, 8, 9, 10, 6),
            (44, 9, 5, 11, 2),
            (67, 7, 8, 10, 8),
            (92, 92, 81, 84, 53, 53, 74, 72),
        ),
        (
            "space_exhibits",
            (
                "Count flight simulator rides allowing resets between rides",
                "Count simulator rides needed to serve the queue",
            ),
            (
                lambda minutes, duration, reset, queue, seats: (
                    (minutes + reset) // (duration + reset)
                ),
                lambda minutes, duration, reset, queue, seats: (
                    (queue + seats - 1) // seats
                ),
            ),
            (75, 8, 2, 41, 5),
            (89, 9, 3, 28, 5),
            (93, 8, 4, 35, 4),
            (95, 10, 2, 25, 4),
            (7, 9, 7, 6, 8, 9, 8, 7),
        ),
        (
            "space_exhibits",
            (
                "Count complete audio guide stops heard",
                "Find seconds heard at the unfinished audio guide stop",
            ),
            (
                lambda minutes, stop_seconds: minutes * 60 // stop_seconds,
                lambda minutes, stop_seconds: minutes * 60 % stop_seconds,
            ),
            (43, 112),
            (65, 142),
            (82, 91),
            (57, 131),
            (23, 4, 27, 66, 54, 6, 26, 14),
        ),
        (
            "camping",
            (
                "Count tents needed for hikers and guides sleeping separately",
                "Count open tent pitches",
            ),
            (
                lambda hikers, guides, beds, pitches, closed: (
                    (hikers + beds - 1) // beds + (guides + beds - 1) // beds
                ),
                lambda hikers, guides, beds, pitches, closed: pitches - closed,
            ),
            (45, 6, 4, 16, 2),
            (71, 7, 3, 30, 4),
            (89, 12, 5, 25, 4),
            (58, 6, 4, 20, 2),
            (14, 14, 27, 26, 21, 21, 17, 18),
        ),
        (
            "camping",
            (
                "Count logs left after scheduled campfires",
                "Count reserve logs for extra nights",
            ),
            (
                lambda logs, nights, per_night, extra: logs - nights * per_night,
                lambda logs, nights, per_night, extra: per_night * extra,
            ),
            (64, 5, 8, 3),
            (54, 7, 6, 2),
            (81, 8, 8, 2),
            (93, 9, 8, 3),
            (24, 24, 12, 12, 17, 16, 21, 24),
        ),
        (
            "camping",
            (
                "Find walking minutes needed to reach camp",
                "Find daylight minutes available after a rest",
            ),
            (
                lambda daylight, rest, km, pace: km * pace,
                lambda daylight, rest, km, pace: daylight - rest,
            ),
            (87, 10, 5, 16),
            (61, 8, 4, 12),
            (89, 5, 6, 15),
            (72, 6, 3, 18),
            (80, 77, 48, 53, 90, 84, 54, 66),
        ),
        (
            "camping",
            (
                "Find flat tarp area in square decimeters",
                "Find tarp area in square decimeters with all edges folded in",
            ),
            (
                lambda width, depth, fold: width * depth,
                lambda width, depth, fold: (width - 2 * fold) * (depth - 2 * fold),
            ),
            (39, 31, 2),
            (46, 32, 1),
            (58, 42, 3),
            (55, 37, 2),
            (1209, 945, 1472, 1320, 2436, 1872, 2035, 1683),
        ),
    )
