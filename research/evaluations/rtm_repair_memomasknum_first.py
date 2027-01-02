"""Hand-authored arithmetic alternatives and expected results for eight fields."""


def pairs():
    """Return cases with inputs H, P, Q and results AH, BH, AP, BP, AQ, BQ."""
    return (
        # Pottery
        (
            "kiln_tile_footprint",
            (
                "Find the shelf area in square millimeters with spacers between columns of square tiles.",
                "Find the shelf area in square millimeters with spacers between rows of square tiles.",
            ),
            (
                lambda side, rows, cols, gap: (
                    (side * cols + (cols - 1) * gap) * side * rows
                ),
                lambda side, rows, cols, gap: (
                    (side * rows + (rows - 1) * gap) * side * cols
                ),
            ),
            (64, 3, 3, 4),
            (74, 4, 2, 3),
            (55, 2, 5, 6),
            (38400, 38400, 44696, 45140, 32890, 31900),
        ),
        (
            "throwing_clay_budget",
            (
                "Budget grams of clay with a fixed trimming allowance per pot.",
                "Budget grams of clay with a percentage allowance on the batch, rounded down.",
            ),
            (
                lambda grams, pots, trim, percent: (grams + trim) * pots,
                lambda grams, pots, trim, percent: (
                    grams * pots * (100 + percent) // 100
                ),
            ),
            (180, 8, 20, 8),
            (150, 5, 18, 12),
            (230, 6, 35, 14),
            (1600, 1555, 840, 840, 1590, 1573),
        ),
        (
            "slab_cut_yield",
            (
                "Count rectangular blanks cut from a clay slab with their short edges along its width.",
                "Count rectangular blanks cut from a clay slab with their long edges along its width.",
            ),
            (
                lambda width, height, long_edge, short_edge: (
                    (width // short_edge) * (height // long_edge)
                ),
                lambda width, height, long_edge, short_edge: (
                    (width // long_edge) * (height // short_edge)
                ),
            ),
            (245, 178, 60, 40),
            (206, 181, 65, 48),
            (284, 137, 70, 40),
            (12, 16, 8, 9, 7, 12),
        ),
        (
            "glaze_powder_purchase",
            (
                "Find the grams of glaze powder to buy in whole small sachets.",
                "Find the grams of glaze powder to buy in whole large sachets.",
            ),
            (
                lambda needed, small, large: (needed + small - 1) // small * small,
                lambda needed, small, large: (needed + large - 1) // large * large,
            ),
            (145, 40, 60),
            (250, 65, 75),
            (210, 45, 70),
            (160, 180, 260, 300, 225, 210),
        ),
        # Birdwatching
        (
            "checklist_species_estimate",
            (
                "Combine species lists after subtracting a whole number of repeats estimated from the morning count.",
                "Combine species lists after subtracting a whole number of repeats estimated from the evening count.",
            ),
            (
                lambda morning, evening, percent: (
                    morning + evening - morning * percent // 100
                ),
                lambda morning, evening, percent: (
                    morning + evening - evening * percent // 100
                ),
            ),
            (44, 44, 25),
            (57, 39, 20),
            (68, 51, 35),
            (77, 77, 85, 89, 96, 102),
        ),
        (
            "hide_sighting_projection",
            (
                "Project whole sightings for a watch using the early sample rate per minute.",
                "Project whole sightings for a watch using the late sample rate per minute.",
            ),
            (
                lambda minutes, early, early_min, late, late_min: (
                    minutes * early // early_min
                ),
                lambda minutes, early, early_min, late, late_min: (
                    minutes * late // late_min
                ),
            ),
            (90, 16, 20, 27, 45),
            (75, 7, 15, 14, 30),
            (105, 8, 21, 19, 35),
            (72, 54, 35, 35, 40, 57),
        ),
        (
            "wetland_flock_estimate",
            (
                "Estimate the wetland bird population using the median of three counts per hectare.",
                "Estimate the wetland bird population using the mean of three counts per hectare, rounding the total down.",
            ),
            (
                lambda hectares, north, south, east: (
                    hectares
                    * (
                        north
                        + south
                        + east
                        - min(north, south, east)
                        - max(north, south, east)
                    )
                ),
                lambda hectares, north, south, east: (
                    hectares * (north + south + east) // 3
                ),
            ),
            (72, 4, 6, 11),
            (48, 3, 9, 9),
            (132, 2, 8, 11),
            (432, 504, 432, 336, 1056, 924),
        ),
        (
            "bird_record_storage",
            (
                "Reserve megabytes for one raw photo per bird record.",
                "Reserve megabytes for a JPEG and an audio clip per bird record.",
            ),
            (
                lambda records, raw, jpeg, audio: records * raw,
                lambda records, raw, jpeg, audio: records * (jpeg + audio),
            ),
            (62, 22, 7, 12),
            (145, 17, 8, 11),
            (85, 31, 9, 14),
            (1364, 1178, 2465, 2755, 2635, 1955),
        ),
        # Museum
        (
            "gallery_tour_departures",
            (
                "Count tour departures using the guide's visitor limit.",
                "Count tour departures using the number of seats on gallery benches.",
            ),
            (
                lambda visitors, limit, benches, seats: (visitors + limit - 1) // limit,
                lambda visitors, limit, benches, seats: (
                    (visitors + benches * seats - 1) // (benches * seats)
                ),
            ),
            (96, 12, 4, 3),
            (130, 15, 5, 4),
            (188, 20, 6, 4),
            (8, 8, 9, 7, 10, 8),
        ),
        (
            "exhibit_light_dose",
            (
                "Find daily lux-hours at a constant light level throughout both opening periods.",
                "Find daily lux-hours with separate light levels for the morning and afternoon.",
            ),
            (
                lambda steady, morning, afternoon, bright, dim: (
                    steady * (morning + afternoon)
                ),
                lambda steady, morning, afternoon, bright, dim: (
                    bright * morning + dim * afternoon
                ),
            ),
            (90, 4, 3, 135, 60),
            (80, 2, 4, 120, 60),
            (110, 3, 5, 175, 90),
            (630, 720, 480, 480, 880, 975),
        ),
        (
            "school_visit_admission",
            (
                "Price a museum visit with a fixed discount on every ticket.",
                "Price a museum visit with complimentary tickets for chaperones.",
            ),
            (
                lambda guests, price, discount, chaperones: guests * (price - discount),
                lambda guests, price, discount, chaperones: (
                    (guests - chaperones) * price
                ),
            ),
            (128, 15, 2, 20),
            (86, 10, 1, 9),
            (143, 12, 3, 17),
            (1664, 1620, 774, 770, 1287, 1512),
        ),
        (
            "display_case_humidity_exposure",
            (
                "Measure cumulative humidity deviation in percentage point hours above the case target.",
                "Measure cumulative humidity deviation in percentage point hours below the case target.",
            ),
            (
                lambda target, high, low, wet_hours, dry_hours: (
                    max(0, high - target) * wet_hours
                ),
                lambda target, high, low, wet_hours, dry_hours: (
                    max(0, target - low) * dry_hours
                ),
            ),
            (54, 69, 46, 4, 5),
            (50, 63, 41, 2, 4),
            (47, 63, 40, 3, 6),
            (60, 40, 26, 36, 48, 42),
        ),
        # Music
        (
            "measure_duration_ms",
            (
                "Find whole milliseconds per measure at a quarter-note tempo using the opening time signature.",
                "Find whole milliseconds per measure at a quarter-note tempo using the closing time signature.",
            ),
            (
                lambda bpm, first_top, first_bottom, last_top, last_bottom: (
                    240000 * first_top // (bpm * first_bottom)
                ),
                lambda bpm, first_top, first_bottom, last_top, last_bottom: (
                    240000 * last_top // (bpm * last_bottom)
                ),
            ),
            (120, 4, 4, 8, 8),
            (96, 3, 4, 5, 8),
            (144, 2, 4, 6, 8),
            (2000, 2000, 1875, 1562, 833, 1250),
        ),
        (
            "edited_set_runtime",
            (
                "Time a set of equally long tracks in seconds with a crossfade between neighbors.",
                "Time a set of equally long tracks in seconds after cutting the opening introduction.",
            ),
            (
                lambda seconds, tracks, fade, intro: (
                    seconds * tracks - fade * (tracks - 1)
                ),
                lambda seconds, tracks, fade, intro: seconds * tracks - intro,
            ),
            (218, 7, 6, 26),
            (182, 5, 4, 16),
            (275, 4, 5, 20),
            (1490, 1500, 894, 894, 1085, 1080),
        ),
        (
            "cello_hire_charge",
            (
                "Quote cello hire at the cheaper of all daily charges and whole weeks rounded up.",
                "Quote cello hire in full weeks plus daily charges for remaining days.",
            ),
            (
                lambda daily, days, weekly: min(
                    daily * days, ((days + 6) // 7) * weekly
                ),
                lambda daily, days, weekly: (days // 7) * weekly + (days % 7) * daily,
            ),
            (48, 9, 200),
            (65, 17, 300),
            (82, 10, 415),
            (400, 296, 900, 795, 820, 661),
        ),
        (
            "recording_size_kb",
            (
                "Estimate audio payload in whole decimal kilobytes from the PCM sample format.",
                "Estimate audio payload in whole decimal kilobytes from the export bitrate.",
            ),
            (
                lambda seconds, khz, bits, channels, kbps: (
                    seconds * khz * bits * channels // 8
                ),
                lambda seconds, khz, bits, channels, kbps: seconds * kbps // 8,
            ),
            (210, 44, 16, 1, 768),
            (144, 48, 16, 2, 1024),
            (240, 96, 24, 2, 3072),
            (18480, 20160, 27648, 18432, 138240, 92160),
        ),
        # Orienteering
        (
            "score_course_penalty",
            (
                "Adjust course points by charging a penalty for each missed control.",
                "Adjust course points by charging a penalty for each started minute of overtime.",
            ),
            (
                lambda points, missed, per_miss, late_seconds, per_minute: (
                    points - missed * per_miss
                ),
                lambda points, missed, per_miss, late_seconds, per_minute: (
                    points - ((late_seconds + 59) // 60) * per_minute
                ),
            ),
            (190, 2, 10, 193, 5),
            (210, 1, 15, 125, 6),
            (165, 3, 8, 107, 10),
            (170, 170, 195, 192, 141, 145),
        ),
        (
            "compass_heading",
            (
                "Set a compass heading in degrees using the clockwise correction printed on the map.",
                "Set a compass heading in degrees using a clockwise correction measured in the field.",
            ),
            (
                lambda bearing, printed, measured: (bearing + printed) % 360,
                lambda bearing, printed, measured: (bearing + measured) % 360,
            ),
            (283, 4, 11),
            (215, 6, 6),
            (71, 12, 8),
            (287, 294, 221, 221, 83, 79),
        ),
        (
            "leg_equivalent_distance",
            (
                "Estimate equivalent meters for a direct leg allowing ten extra meters per meter climbed.",
                "Estimate equivalent meters for a level route adding the detour to the direct distance.",
            ),
            (
                lambda direct, climb, detour: direct + 10 * climb,
                lambda direct, climb, detour: direct + detour,
            ),
            (225, 16, 105),
            (175, 12, 100),
            (280, 5, 80),
            (385, 330, 295, 275, 330, 360),
        ),
        (
            "course_time_forecast",
            (
                "Forecast whole seconds on course from an overall pace in seconds per kilometer.",
                "Forecast whole seconds on course from running pace and a stop at each control.",
            ),
            (
                lambda pace, meters, controls, running_pace, stop: (
                    pace * meters // 1000
                ),
                lambda pace, meters, controls, running_pace, stop: (
                    running_pace * meters // 1000 + controls * stop
                ),
            ),
            (285, 4200, 7, 252, 15),
            (250, 3400, 5, 220, 14),
            (273, 5100, 8, 260, 17),
            (1197, 1163, 850, 818, 1392, 1462),
        ),
        # Skiing
        (
            "ski_day_vertical",
            (
                "Project vertical meters descended by repeating the ridge run.",
                "Project vertical meters descended by repeating the forest run.",
            ),
            (
                lambda ridge_drop, ridge_laps, forest_drop, forest_laps: (
                    ridge_drop * ridge_laps
                ),
                lambda ridge_drop, ridge_laps, forest_drop, forest_laps: (
                    forest_drop * forest_laps
                ),
            ),
            (240, 6, 180, 8),
            (210, 8, 270, 7),
            (185, 11, 260, 8),
            (1440, 1440, 1680, 1890, 2035, 2080),
        ),
        (
            "lift_ticket_cost",
            (
                "Price ski lift access using unlimited day tickets.",
                "Price ski lift access with a ride bundle plus extra individual rides.",
            ),
            (
                lambda daily, days, bundle, extras, single: daily * days,
                lambda daily, days, bundle, extras, single: bundle + extras * single,
            ),
            (78, 4, 260, 3, 12),
            (87, 3, 225, 4, 9),
            (92, 6, 435, 8, 11),
            (312, 296, 261, 261, 552, 523),
        ),
        (
            "skin_track_minutes",
            (
                "Estimate whole ski touring minutes using elevation gain and vertical meters per hour.",
                "Estimate whole ski touring minutes using track length and travel speed in meters per hour.",
            ),
            (
                lambda gain, climb_rate, length, speed: gain * 60 // climb_rate,
                lambda gain, climb_rate, length, speed: length * 60 // speed,
            ),
            (260, 400, 2700, 3600),
            (120, 300, 1200, 3600),
            (285, 450, 1800, 3600),
            (39, 45, 24, 20, 38, 30),
        ),
        (
            "rental_ski_length",
            (
                "Find a target ski length in centimeters by deducting a skill allowance from height.",
                "Find a target ski length in centimeters by rounding height down to a stock size increment.",
            ),
            (
                lambda height, allowance, increment: height - allowance,
                lambda height, allowance, increment: height // increment * increment,
            ),
            (175, 12, 5),
            (168, 6, 10),
            (184, 3, 10),
            (163, 175, 162, 160, 181, 180),
        ),
        # Boardgames
        (
            "opening_hand_limit",
            (
                "Find the largest equal hand after reserving setup cards for each player.",
                "Find the largest equal hand after setting aside a shared market deck.",
            ),
            (
                lambda cards, players, setup, market: cards // players - setup,
                lambda cards, players, setup, market: (cards - market) // players,
            ),
            (80, 4, 3, 12),
            (73, 5, 2, 14),
            (118, 6, 3, 25),
            (17, 17, 12, 11, 16, 15),
        ),
        (
            "collection_end_score",
            (
                "Add a collection bonus to the base score for every full set of tokens.",
                "Add a collection bonus to the base score for every distinct token type.",
            ),
            (
                lambda base, tokens, set_size, bonus, types: (
                    base + (tokens // set_size) * bonus
                ),
                lambda base, tokens, set_size, bonus, types: base + types * bonus,
            ),
            (52, 11, 3, 5, 4),
            (43, 10, 2, 4, 5),
            (69, 14, 3, 6, 3),
            (67, 72, 63, 63, 93, 87),
        ),
        (
            "table_width_needed",
            (
                "Find the table width in centimeters for a game board with a tray on either side.",
                "Find the table width in centimeters for a game board beside a row of card slots.",
            ),
            (
                lambda board, tray, slots, slot_width: board + 2 * tray,
                lambda board, tray, slots, slot_width: board + slots * slot_width,
            ),
            (58, 11, 5, 4),
            (72, 12, 7, 4),
            (65, 15, 9, 3),
            (80, 78, 96, 100, 95, 92),
        ),
        (
            "dice_challenge_hits",
            (
                "Estimate whole successes when one six-sided die must reach the standard target.",
                "Estimate whole successes when either of two six-sided dice must reach the harder target.",
            ),
            (
                lambda attempts, standard, harder: attempts * (7 - standard) // 6,
                lambda attempts, standard, harder: (
                    attempts * (36 - (harder - 1) ** 2) // 36
                ),
            ),
            (72, 3, 5),
            (144, 4, 6),
            (180, 2, 5),
            (48, 40, 72, 44, 150, 100),
        ),
        # Bookbinding
        (
            "text_block_thickness",
            (
                "Estimate spine thickness in micrometers from the number of leaves and paper caliper.",
                "Estimate spine thickness in micrometers from the number and thickness of folded signatures.",
            ),
            (
                lambda leaves, caliper, signatures, folded: leaves * caliper,
                lambda leaves, caliper, signatures, folded: signatures * folded,
            ),
            (120, 100, 15, 800),
            (144, 95, 12, 1200),
            (192, 105, 16, 1150),
            (12000, 12000, 13680, 14400, 20160, 18400),
        ),
        (
            "sewing_thread_length",
            (
                "Estimate thread in millimeters with an extra tail allowance on every signature.",
                "Estimate thread in millimeters with a few extra spine lengths for finishing.",
            ),
            (
                lambda spine, signatures, tail, extra: (spine + tail) * signatures,
                lambda spine, signatures, tail, extra: spine * (signatures + extra),
            ),
            (185, 10, 42, 2),
            (190, 10, 38, 2),
            (155, 9, 45, 2),
            (2270, 2220, 2280, 2280, 1800, 1705),
        ),
        (
            "edition_paper_order",
            (
                "Order sheets for a print run with a percentage spoilage allowance rounded up.",
                "Order sheets for a print run with a fixed number of spares per copy.",
            ),
            (
                lambda copies, sheets, percent, spares: (
                    (copies * sheets * (100 + percent) + 99) // 100
                ),
                lambda copies, sheets, percent, spares: copies * (sheets + spares),
            ),
            (112, 9, 10, 1),
            (68, 16, 8, 1),
            (182, 12, 7, 1),
            (1109, 1120, 1176, 1156, 2337, 2366),
        ),
        (
            "cover_cloth_area",
            (
                "Calculate square millimeters of cloth for a continuous wrap covering both boards and the spine.",
                "Calculate square millimeters of cloth for two separately wrapped boards with turn-ins on all edges.",
            ),
            (
                lambda width, height, spine, turn: (
                    (2 * width + spine + 2 * turn) * (height + 2 * turn)
                ),
                lambda width, height, spine, turn: (
                    2 * (width + 2 * turn) * (height + 2 * turn)
                ),
            ),
            (154, 220, 14, 12),
            (131, 204, 18, 16),
            (172, 247, 20, 15),
            (84424, 86864, 73632, 76936, 109138, 111908),
        ),
    )
