"""Paired numerical estimates with three observations per tool."""


def pairs():
    """Return the cases in field order, with expected values interleaved by input."""
    return (
        # Lumber
        (
            "billable_board_length",
            (
                "Round the board length up to a sale increment.",
                "Apply the minimum billable board length.",
            ),
            (
                lambda length, step, minimum: (length + step - 1) // step * step,
                lambda length, step, minimum: max(length, minimum),
            ),
            (573, 25, 575),
            (641, 20, 700),
            (728, 50, 670),
            (575, 575, 660, 700, 750, 728),
        ),
        (
            "sawmill_net_proceeds",
            (
                "Deduct a handling fee for each board sold.",
                "Deduct a single handling fee from the lot proceeds.",
            ),
            (
                lambda boards, price, fee, flat: boards * (price - fee),
                lambda boards, price, fee, flat: boards * price - flat,
            ),
            (342, 6, 2, 540),
            (480, 12, 1, 480),
            (425, 8, 2, 960),
            (1368, 1512, 5280, 5280, 2550, 2440),
        ),
        (
            "usable_timber_length",
            (
                "Estimate usable length from the percentage lost to defects.",
                "Subtract the measured trim from the timber length.",
            ),
            (
                lambda length, loss_pct, trim: length * (100 - loss_pct) // 100,
                lambda length, loss_pct, trim: length - trim,
            ),
            (625, 8, 30),
            (390, 5, 24),
            (510, 6, 50),
            (575, 595, 370, 366, 479, 460),
        ),
        (
            "lumber_load_mass",
            (
                "Subtract the empty trailer mass from the loaded mass.",
                "Estimate the load from the board count and sample mass.",
            ),
            (
                lambda gross, tare, boards, sample: gross - tare,
                lambda gross, tare, boards, sample: boards * sample,
            ),
            (990, 390, 32, 20),
            (755, 175, 29, 18),
            (820, 140, 35, 19),
            (600, 640, 580, 522, 680, 665),
        ),
        # Rental
        (
            "rental_period_charge",
            (
                "Cap the daily rental charges at the period limit.",
                "Waive the daily rate on promotional days.",
            ),
            (
                lambda rate, days, cap, free_days: min(rate * days, cap),
                lambda rate, days, cap, free_days: rate * (days - free_days),
            ),
            (320, 5, 1280, 1),
            (550, 7, 2650, 2),
            (435, 6, 1570, 1),
            (1280, 1280, 2650, 2750, 1570, 2175),
        ),
        (
            "equipment_security_deposit",
            (
                "Hold a percentage of the rental total subject to a minimum.",
                "Hold two days of equipment rent as a deposit.",
            ),
            (
                lambda rate, days, percent, minimum: max(
                    minimum, rate * days * percent // 100
                ),
                lambda rate, days, percent, minimum: 2 * rate,
            ),
            (340, 8, 30, 500),
            (495, 5, 40, 625),
            (720, 9, 20, 800),
            (816, 680, 990, 990, 1296, 1440),
        ),
        (
            "vehicle_mileage_surcharge",
            (
                "Charge for miles beyond the combined daily allowances.",
                "Charge for miles beyond the prepaid mileage package.",
            ),
            (
                lambda miles, days, daily, prepaid, rate: (
                    max(0, miles - days * daily) * rate
                ),
                lambda miles, days, daily, prepaid, rate: (
                    max(0, miles - prepaid) * rate
                ),
            ),
            (525, 3, 130, 420, 4),
            (674, 5, 90, 400, 3),
            (839, 4, 180, 650, 5),
            (540, 420, 672, 822, 595, 945),
        ),
        (
            "late_return_penalty",
            (
                "Bill each started hour of late use.",
                "Add a fixed penalty to full hours past the grace period.",
            ),
            (
                lambda minutes, hourly, penalty, grace: (minutes + 59) // 60 * hourly,
                lambda minutes, hourly, penalty, grace: (
                    penalty + max(0, minutes - grace) // 60 * hourly
                ),
            ),
            (355, 20, 35, 30),
            (504, 25, 20, 15),
            (665, 18, 42, 35),
            (120, 135, 225, 220, 216, 222),
        ),
        # Reservoir
        (
            "reservoir_supply_days",
            (
                "Estimate full days of supply without further inflow.",
                "Allow for replenishment and protect the reserve volume.",
            ),
            (
                lambda stock, release, reserve, inflow: stock // release,
                lambda stock, release, reserve, inflow: (
                    (stock - reserve) // (release - inflow)
                ),
            ),
            (600, 30, 80, 4),
            (945, 45, 60, 7),
            (702, 26, 150, 3),
            (20, 20, 21, 23, 27, 24),
        ),
        (
            "reservoir_volume_change",
            (
                "Estimate volume change from the gauge rise and surface area.",
                "Calculate volume change from metered inflow and discharge.",
            ),
            (
                lambda level, prior, area, inflow, discharge: (level - prior) * area,
                lambda level, prior, area, inflow, discharge: inflow - discharge,
            ),
            (581, 575, 22, 205, 61),
            (724, 717, 26, 223, 41),
            (474, 466, 25, 218, 32),
            (132, 144, 182, 182, 200, 186),
        ),
        (
            "refill_tanker_trips",
            (
                "Cover the entire reservoir shortfall with full tankers.",
                "Account for diverted water and delivery losses per tanker.",
            ),
            (
                lambda need, tank, diversion, loss: (need + tank - 1) // tank,
                lambda need, tank, diversion, loss: (
                    (need - diversion + tank - loss - 1) // (tank - loss)
                ),
            ),
            (684, 75, 54, 18),
            (530, 68, 155, 6),
            (860, 90, 100, 24),
            (10, 12, 8, 7, 10, 12),
        ),
        (
            "sediment_removal_cost",
            (
                "Price reservoir dredging by crew days.",
                "Price reservoir dredging by volume of sediment removed.",
            ),
            (
                lambda day_rate, days, volume, unit_rate: day_rate * days,
                lambda day_rate, days, volume, unit_rate: volume * unit_rate,
            ),
            (450, 3, 220, 7),
            (715, 4, 450, 6),
            (540, 6, 775, 4),
            (1350, 1540, 2860, 2700, 3240, 3100),
        ),
        # Robotics
        (
            "gantry_move_time",
            (
                "Allow simultaneous axis motion followed by settling.",
                "Subtract measured overlap from the sum of axis travel times.",
            ),
            (
                lambda x_time, y_time, settle, overlap: max(x_time, y_time) + settle,
                lambda x_time, y_time, settle, overlap: x_time + y_time - overlap,
            ),
            (450, 235, 35, 200),
            (531, 260, 15, 195),
            (389, 178, 25, 139),
            (485, 485, 546, 596, 414, 428),
        ),
        (
            "rover_travel_mm",
            (
                "Convert encoder ticks to distance using the wheel circumference.",
                "Integrate the commanded speed over the elapsed milliseconds.",
            ),
            (
                lambda ticks, wheel_mm, ticks_per_turn, elapsed_ms, mm_per_sec: (
                    ticks * wheel_mm // ticks_per_turn
                ),
                lambda ticks, wheel_mm, ticks_per_turn, elapsed_ms, mm_per_sec: (
                    elapsed_ms * mm_per_sec // 1000
                ),
            ),
            (840, 210, 360, 1400, 340),
            (720, 200, 400, 1500, 240),
            (512, 250, 320, 1800, 230),
            (490, 476, 360, 360, 400, 414),
        ),
        (
            "robot_charge_remaining",
            (
                "Deduct the estimated motor draw from a full battery.",
                "Convert the charge gauge percentage to milliamp hours.",
            ),
            (
                lambda capacity, current, minutes, gauge: (
                    capacity - current * minutes // 60
                ),
                lambda capacity, current, minutes, gauge: capacity * gauge // 100,
            ),
            (890, 120, 45, 85),
            (660, 240, 35, 81),
            (920, 330, 20, 84),
            (800, 756, 520, 534, 810, 772),
        ),
        (
            "successful_robot_picks",
            (
                "Count pick attempts without a rejection.",
                "Count picked parts in full trays and the open tray.",
            ),
            (
                lambda attempts, rejects, trays, slots, loose: attempts - rejects,
                lambda attempts, rejects, trays, slots, loose: trays * slots + loose,
            ),
            (750, 19, 24, 30, 17),
            (483, 11, 18, 25, 16),
            (823, 31, 22, 36, 6),
            (731, 737, 472, 466, 792, 798),
        ),
        # Ceremonies
        (
            "ceremony_seating_plan",
            (
                "Reserve seats for all guests and their escorts.",
                "Set out complete rows to accommodate the guest list.",
            ),
            (
                lambda guests, escorts, row_size: guests + escorts,
                lambda guests, escorts, row_size: (
                    (guests + row_size - 1) // row_size * row_size
                ),
            ),
            (587, 13, 25),
            (812, 24, 30),
            (637, 9, 50),
            (600, 600, 836, 840, 646, 650),
        ),
        (
            "diploma_presentation_seconds",
            (
                "Time the procession by waves of graduates crossing in parallel.",
                "Total the presentation windows assigned to departments.",
            ),
            (
                lambda graduates, lanes, crossing, departments, window: (
                    (graduates + lanes - 1) // lanes * crossing
                ),
                lambda graduates, lanes, crossing, departments, window: (
                    departments * window
                ),
            ),
            (515, 3, 8, 15, 87),
            (600, 4, 12, 20, 90),
            (765, 5, 11, 18, 88),
            (1376, 1305, 1800, 1800, 1683, 1584),
        ),
        (
            "printed_ceremony_programs",
            (
                "Supply one program per pair of guests plus staff copies.",
                "Round up expected demand using the guest pickup rate.",
            ),
            (
                lambda guests, staff, pickup_pct: (guests + 1) // 2 + staff,
                lambda guests, staff, pickup_pct: (guests * pickup_pct + 99) // 100,
            ),
            (446, 30, 54),
            (750, 15, 57),
            (589, 25, 59),
            (253, 241, 390, 428, 320, 348),
        ),
        (
            "ceremonial_ribbon_length",
            (
                "Line both sides of the aisle and tie a bow on each post.",
                "Trim the aisle perimeter except for the entrance gap.",
            ),
            (
                lambda length, posts, bow, width, gap: 2 * length + posts * bow,
                lambda length, posts, bow, width, gap: 2 * (length + width) - gap,
            ),
            (684, 12, 40, 280, 60),
            (790, 16, 45, 350, 120),
            (925, 20, 38, 360, 80),
            (1848, 1868, 2300, 2160, 2610, 2490),
        ),
        # Postal
        (
            "parcel_chargeable_weight",
            (
                "Round dimensional weight up using the carrier divisor.",
                "Add packing material to the measured contents weight.",
            ),
            (
                lambda volume, divisor, contents, packing: (
                    (volume + divisor - 1) // divisor
                ),
                lambda volume, divisor, contents, packing: contents + packing,
            ),
            (900, 5, 145, 35),
            (814, 4, 169, 29),
            (735, 6, 118, 16),
            (180, 180, 204, 198, 123, 134),
        ),
        (
            "letter_postage_budget",
            (
                "Apply a bulk mailing discount to individual stamp prices.",
                "Buy enough whole stamp booklets for the mailing.",
            ),
            (
                lambda letters, stamp, discount, size, booklet: (
                    letters * stamp - discount
                ),
                lambda letters, stamp, discount, size, booklet: (
                    (letters + size - 1) // size * booklet
                ),
            ),
            (435, 8, 150, 20, 156),
            (650, 10, 260, 25, 240),
            (726, 9, 380, 30, 253),
            (3330, 3432, 6240, 6240, 6154, 6325),
        ),
        (
            "mailbag_count",
            (
                "Estimate bags from total letter weight and the bag weight limit.",
                "Estimate bags from the number of letter slots per bag.",
            ),
            (
                lambda letters, weight, limit, slots: (
                    (letters * weight + limit - 1) // limit
                ),
                lambda letters, weight, limit, slots: (letters + slots - 1) // slots,
            ),
            (970, 12, 2000, 150),
            (615, 24, 1500, 80),
            (845, 22, 1800, 110),
            (6, 7, 10, 8, 11, 8),
        ),
        (
            "hourly_mail_sorting",
            (
                "Extrapolate the observed scan count to an hour.",
                "Estimate hourly throughput from lane speeds and downtime.",
            ),
            (
                lambda scanned, minutes, lanes, rate, downtime: scanned * 60 // minutes,
                lambda scanned, minutes, lanes, rate, downtime: (
                    lanes * rate * (60 - downtime)
                ),
            ),
            (385, 15, 3, 9, 5),
            (670, 24, 4, 8, 4),
            (905, 30, 5, 6, 3),
            (1540, 1485, 1675, 1792, 1810, 1710),
        ),
        # Telemetry
        (
            "telemetry_storage_bytes",
            (
                "Add a single header to the raw sample payload.",
                "Total the bytes in fixed size compressed frames.",
            ),
            (
                lambda samples, sample_bytes, header, frames, frame_bytes: (
                    samples * sample_bytes + header
                ),
                lambda samples, sample_bytes, header, frames, frame_bytes: (
                    frames * frame_bytes
                ),
            ),
            (500, 2, 24, 8, 128),
            (704, 4, 32, 22, 120),
            (831, 3, 48, 40, 60),
            (1024, 1024, 2848, 2640, 2541, 2400),
        ),
        (
            "corrected_sensor_timestamp",
            (
                "Shift the sensor timestamp by the measured clock offset.",
                "Rescale the sensor clock in thousandths and add transit delay.",
            ),
            (
                lambda raw, offset, scale, delay: raw + offset,
                lambda raw, offset, scale, delay: raw * scale // 1000 + delay,
            ),
            (760, 21, 1030, 3),
            (810, 23, 1020, 7),
            (574, 15, 1025, 6),
            (781, 785, 833, 833, 589, 594),
        ),
        (
            "packet_delivery_per_thousand",
            (
                "Use acknowledged packets to estimate deliveries per thousand.",
                "Subtract reported losses per thousand from a perfect delivery rate.",
            ),
            (
                lambda sent, acknowledged, lost: acknowledged * 1000 // sent,
                lambda sent, acknowledged, lost: 1000 - lost * 1000 // sent,
            ),
            (640, 600, 45),
            (815, 767, 42),
            (930, 880, 54),
            (937, 930, 941, 949, 946, 942),
        ),
        (
            "signal_alert_threshold",
            (
                "Set the alert three standard deviations above the mean.",
                "Use the upper quartile plus one and a half interquartile ranges.",
            ),
            (
                lambda mean, deviation, upper, lower: mean + 3 * deviation,
                lambda mean, deviation, upper, lower: upper + 3 * (upper - lower) // 2,
            ),
            (560, 28, 590, 540),
            (448, 38, 481, 439),
            (721, 29, 753, 719),
            (644, 665, 562, 544, 808, 804),
        ),
        # Planetarium
        (
            "planetarium_audience_capacity",
            (
                "Deduct blocked seats from the dome's listed capacity.",
                "Add accessible spaces to regular seating in the dome.",
            ),
            (
                lambda listed, blocked, rows, seats, accessible: listed - blocked,
                lambda listed, blocked, rows, seats, accessible: (
                    rows * seats + accessible
                ),
            ),
            (425, 13, 20, 20, 12),
            (550, 30, 24, 22, 8),
            (646, 14, 28, 22, 6),
            (412, 412, 520, 536, 632, 622),
        ),
        (
            "dome_projection_frames",
            (
                "Count projection frames at the specified playback rate.",
                "Count frames in scheduled clips excluding blackout slots.",
            ),
            (
                lambda duration, fps, slots, blackouts, clip_frames: duration * fps,
                lambda duration, fps, slots, blackouts, clip_frames: (
                    (slots - blackouts) * clip_frames
                ),
            ),
            (734, 30, 78, 2, 300),
            (420, 24, 16, 2, 720),
            (965, 25, 35, 1, 720),
            (22020, 22800, 10080, 10080, 24125, 24480),
        ),
        (
            "dome_pixels_per_degree",
            (
                "Estimate angular resolution from the projector width and field of view.",
                "Calibrate angular resolution from two projected reference stars.",
            ),
            (
                lambda pixels, field_deg, separation, angle_deg: pixels // field_deg,
                lambda pixels, field_deg, separation, angle_deg: (
                    separation // angle_deg
                ),
            ),
            (805, 90, 145, 14),
            (910, 85, 170, 21),
            (682, 72, 163, 15),
            (8, 10, 10, 8, 9, 10),
        ),
        (
            "projected_star_count",
            (
                "Filter stars above the horizon by the share too faint to display.",
                "Estimate displayed stars from the count in a typical dome sector.",
            ),
            (
                lambda catalog, below, faint_pct, sectors, sample: (
                    (catalog - below) * (100 - faint_pct) // 100
                ),
                lambda catalog, below, faint_pct, sectors, sample: sectors * sample,
            ),
            (885, 360, 8, 14, 34),
            (742, 320, 15, 12, 31),
            (916, 465, 12, 15, 25),
            (483, 476, 358, 372, 396, 375),
        ),
    )
