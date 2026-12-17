"""collision_rules.py: the collision-detection logic (Phase 3).

Everything else in this project finds and follows the vehicles. This file
decides what counts as a crash.

The idea: any one signal alone gives false alarms, so we require four.
  1. OVERLAP     two vehicles' boxes overlap            (iou)
     Alone, this fires on cars waiting close together at a red light
     and on cars passing in the next lane.
  2. SUDDEN STOP one of them slows down sharply          (sudden_slowdown)
     Alone, this fires on any hard brake.
  3. AFTERMATH   both stay stopped for a while after    (stopped_for)
     Alone, this fires on every red light.
  4. CLOSING     the two were coming AT each other just  (closing_speed)
                 before the overlap
     Alone, this fires on every near miss. Added Dec 16, 2026, because a
     real stop-and-go traffic jam passed signals 1-3: cars side by side
     overlap on camera, brake together and sit still, but they move
     TOGETHER, so the distance between them barely changes.
Together: overlap + a sudden stop + both cars staying put + a fast approach
is what a crash looks like, and the traps above each fail at least one.

Check it with:   python check_rules.py

Code written with an AI assistant (Claude). The AI also ran the threshold
experiments (sweep_thresholds.py); choosing the values below from them, and
the evaluation results, are Richard's work.
"""

import numpy as np

from tracks import active_tracks, all_frames

# ---------------------------------------------------------------------
# Thresholds. Tune these on real video (that's Phase 4).
# Speeds are in vehicle lengths per second (see tracks.py).
#
# Each threshold is the level where a signal counts as "definitely
# yes" (score 1.0). detect_collisions alerts when every signal reaches
# at least min_score of its threshold. With the default min_score of 0.5,
# a slowdown of 0.75 and a stop of 1.0 s are already enough.
# ---------------------------------------------------------------------
IOU_MIN = 0.05            # boxes must overlap at least this much (a gate, not scored)
SLOWDOWN_MIN = 1.5        # speed drop that counts as fully "sudden", lengths/s
SLOWDOWN_WINDOW_S = 0.5   # ...measured over this many seconds
STOP_SPEED = 0.3          # below this speed a vehicle counts as stopped (Dec 16 2026: row A kept 0.3)
STOP_SECONDS = 2.0        # how long both must stay stopped to be fully "yes" (was 3.0; Dec 16 2026, row A)
LOOKAHEAD_S = 1.0         # how soon after the overlap the stop must begin
CLOSING_MIN = 1.0         # approach speed that counts as fully "coming at each other", lengths/s (0 = signal off)
CLOSING_WINDOW_S = 0.5    # ...measured over this many seconds before the overlap


def iou(box_a, box_b):
    """Intersection over union: how much two boxes (x1, y1, x2, y2) overlap,
    from 0 (not touching) to 1 (identical)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    # The overlap rectangle starts at the larger of the two left edges and
    # ends at the smaller of the two right edges (same for top/bottom).
    overlap_w = min(ax2, bx2) - max(ax1, bx1)
    overlap_h = min(ay2, by2) - max(ay1, by1)
    if overlap_w <= 0 or overlap_h <= 0:
        return 0.0  # no overlap (or just touching at an edge)

    intersection = overlap_w * overlap_h
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - intersection  # subtract so the overlap isn't counted twice
    return float(intersection / union)


def sudden_slowdown(track, i, window_s=SLOWDOWN_WINDOW_S):
    """How much the vehicle's speed dropped over the last window_s seconds
    (ending at index i), in vehicle lengths per second. 0 if it held speed
    or sped up."""
    # Index of the sample window_s seconds earlier. If that's before the
    # track began, index_at_time gives 0 (the track's first sample).
    j = track.index_at_time(track.t[i] - window_s)
    j = min(j, i)

    drop = track.speed_rel[j] - track.speed_rel[i]
    return float(max(drop, 0.0))


def stopped_for(track, i, stop_speed=STOP_SPEED):
    """How many seconds the vehicle stays stopped, starting at index i,
    until it moves again or the track ends. 0 if it's moving at index i."""
    if track.speed_rel[i] >= stop_speed:
        return 0.0

    last = i
    # Walk forward while the next sample is still below the stop speed.
    while last + 1 < len(track) and track.speed_rel[last + 1] < stop_speed:
        last += 1
    return float(track.t[last] - track.t[i])


def _longest_stop_soon_after(track, i):
    """The longest stop that begins within LOOKAHEAD_S seconds after index i.
    (At the moment boxes first overlap, the cars are still moving; the stop
    comes a fraction of a second later.)"""
    end = track.index_at_time(track.t[i] + LOOKAHEAD_S)
    if end is None:
        end = len(track) - 1  # track ends within the lookahead window

    longest = 0.0
    for k in range(i, end + 1):
        longest = max(longest, stopped_for(track, k))
    return longest


def closing_speed(track_a, i, track_b, j, window_s=CLOSING_WINDOW_S):
    """How fast the two vehicles were getting closer over the last window_s
    seconds (ending at indexes i and j), in vehicle lengths per second.
    0 if they kept the same distance or moved apart.

    Cars side by side in a jam move together, so their distance hardly
    changes: about 0. In a crash one drives INTO the other: large."""
    t_now = track_a.t[i]
    ja = track_a.index_at_time(t_now - window_s)
    jb = track_b.index_at_time(t_now - window_s)
    t_then = max(track_a.t[ja], track_b.t[jb])   # both must have been seen back then
    ja, jb = track_a.index_at_time(t_then), track_b.index_at_time(t_then)
    elapsed = t_now - t_then
    if elapsed < 0.1:
        return 0.0   # one of them only just appeared: can't tell
    gap_then = np.hypot(*(track_a.centers[ja] - track_b.centers[jb]))
    gap_now = np.hypot(*(track_a.centers[i] - track_b.centers[j]))
    size = (track_a.length[i] + track_b.length[j]) / 2   # pixels -> vehicle lengths
    return float(max(gap_then - gap_now, 0.0) / elapsed / max(size, 1.0))


def detect_collisions(tracks, fps, min_score=0.5):
    """Find collisions. Returns a list of alerts, each a dict:
        {"time_s", "frame", "track_ids", "score"}
    `fps` isn't used, but evaluate.py and find_collisions.py pass it in."""
    alerts = []
    already_flagged = set()  # pairs we've alerted on, so one crash = one alert

    for frame in all_frames(tracks):
        vehicles = active_tracks(tracks, frame)  # [(track, index), ...] seen in this frame

        # Look at every PAIR of vehicles once (a with b, never b with a again).
        for a_pos in range(len(vehicles)):
            for b_pos in range(a_pos + 1, len(vehicles)):
                track_a, i = vehicles[a_pos]
                track_b, j = vehicles[b_pos]
                pair = tuple(sorted((track_a.track_id, track_b.track_id)))
                if pair in already_flagged:
                    continue

                # 1. OVERLAP: not touching means not a crash. Skip the rest.
                overlap = iou(track_a.boxes[i], track_b.boxes[j])
                if overlap < IOU_MIN:
                    continue

                # 2. SUDDEN STOP: only one car needs to brake sharply
                #    (in a rear-end crash, the car in front was already stopped).
                slowdown = max(sudden_slowdown(track_a, i), sudden_slowdown(track_b, j))

                # 3. AFTERMATH: BOTH must stay stopped. Taking the smaller of
                #    the two means a car that drives away cancels the alert.
                both_stopped = min(_longest_stop_soon_after(track_a, i),
                                   _longest_stop_soon_after(track_b, j))

                # 4. CLOSING: were they coming at each other, or just
                #    drifting along side by side (traffic jam)?
                if CLOSING_MIN > 0:
                    closing = min(closing_speed(track_a, i, track_b, j) / CLOSING_MIN, 1.0)
                else:
                    closing = 1.0   # signal switched off

                # Score each signal from 0 to 1 against its threshold, and
                # take the weakest: every signal has to be present.
                score = min(min(slowdown / SLOWDOWN_MIN, 1.0),
                            min(both_stopped / STOP_SECONDS, 1.0),
                            closing)

                if score >= min_score:
                    alerts.append({
                        # Alert once the stop has lasted long enough to be
                        # sure, not at the moment of impact.
                        "time_s": float(track_a.t[i]) + STOP_SECONDS,
                        "frame": int(frame),
                        "track_ids": pair,
                        "score": float(score),
                    })
                    already_flagged.add(pair)

    return alerts
