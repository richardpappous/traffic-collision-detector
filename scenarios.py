"""scenarios.py: made-up traffic situations with known answers.

Each scenario builds the tracks a perfect detector would produce for a
simple situation: a crash, a red-light queue, a near miss, and so on. They
let you test your collision rules before you have any real video, and
check_rules.py uses them.

Run it to save every scenario as a tracks CSV (plus a labels file), so you
can also try find_collisions.py and evaluate.py on them:

    python scenarios.py
    python evaluate.py --labels outputs/labels_synthetic.csv

Picture: a 1280 x 720 camera view at 30 fps. Cars driving left-right are
boxes 120 x 60 px; cars driving up-down are 60 x 120 px. Speeds of 300 px/s
are about 2.5 vehicle lengths per second.
"""

import csv
from pathlib import Path

import numpy as np

from tracks import build_track, save_tracks, tracks_to_rows

FPS, W, H = 30, 1280, 720
DT = 1 / FPS
HORIZ, VERT = (120, 60), (60, 120)   # box (width, height)


# ------------------------------------------------------------------ helpers

def times(duration):
    return np.arange(int(round(duration * FPS))) * DT


def brake(t, v0, t_start, dur, t_go=None, go_dur=1.0):
    """Speed profile: v0, then slows linearly to 0 over `dur` seconds from
    t_start; optionally speeds back up to v0 over go_dur from t_go."""
    v = np.full_like(t, float(v0))
    v = np.where(t >= t_start, v0 * np.clip(1 - (t - t_start) / dur, 0, 1), v)
    if t_go is not None:
        v = np.where(t >= t_go, v0 * np.clip((t - t_go) / go_dur, 0, 1), v)
    return v


def path(t, start, direction, speed):
    """Positions from a start point, a direction and a speed at each time."""
    speed = np.broadcast_to(np.asarray(speed, float), t.shape)
    dist = np.concatenate([[0.0], np.cumsum((speed[1:] + speed[:-1]) / 2 * DT)])
    return start[0] + direction[0] * dist, start[1] + direction[1] * dist


def vehicle(track_id, t, cx, cy, size, noise=0.0, rng=None, drop_frames=(), cls="car"):
    """Track for one vehicle: keeps only the frames where it's in view."""
    w, h = size
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    if noise:
        boxes = boxes + rng.normal(0, noise, boxes.shape)
    frames = np.round(t * FPS).astype(int)
    keep = (cx + w / 2 > 0) & (cx - w / 2 < W) & (cy + h / 2 > 0) & (cy - h / 2 < H)
    keep &= ~np.isin(frames, list(drop_frames))
    if keep.sum() < 2:
        return None
    return build_track(track_id, cls, frames[keep], t[keep], boxes[keep], FPS)


def collect(*tracks):
    return {tr.track_id: tr for tr in tracks if tr is not None}


# ------------------------------------------------------------------ scenarios
# Each returns (tracks, crash_times, duration_s, description).

def t_bone(noise=0.0, seed=0):
    """Car 1 drives right, car 2 drives up; they meet at t = 3.0 s, both
    stop within 0.25 s and stay stopped."""
    rng = np.random.default_rng(seed)
    t = times(12)
    x1, y1 = path(t, (640 - 300 * 3, 360), (1, 0), brake(t, 300, 3.0, 0.25))
    x2, y2 = path(t, (660, 380 + 300 * 3), (0, -1), brake(t, 300, 3.0, 0.25))
    drop = (88, 89) if noise else ()
    return (collect(vehicle(1, t, x1, y1, HORIZ, noise, rng, drop),
                    vehicle(2, t, x2, y2, VERT, noise, rng)),
            [3.0], 12.0, "T-bone crash at an intersection")


def rear_end():
    """Car 1 waits at a light. Car 2 drives into its back at t = 4.0 s,
    stopping in 0.2 s."""
    t = times(12)
    x2, y2 = path(t, (610 - 300 * 4, 360), (1, 0), brake(t, 300, 4.0, 0.2))
    return (collect(vehicle(1, t, np.full_like(t, 700.0), np.full_like(t, 360.0), HORIZ),
                    vehicle(2, t, x2, y2, HORIZ)),
            [4.0], 12.0, "rear-end crash into a stopped car")


def red_light_queue():
    """Cars 2 and 3 brake gently and stop close behind car 1 at a red light.
    Their boxes overlap (camera perspective) but nobody crashed."""
    t = times(12)
    x2, y2 = path(t, (265 - 300 * 3, 360), (1, 0), brake(t, 300, 3.0, 2.5))
    x3, y3 = path(t, (225 - 300 * 6, 360), (1, 0), brake(t, 300, 6.0, 2.0))
    return (collect(vehicle(1, t, np.full_like(t, 700.0), np.full_like(t, 360.0), HORIZ),
                    vehicle(2, t, x2, y2, HORIZ), vehicle(3, t, x3, y3, HORIZ)),
            [], 12.0, "cars queue gently at a red light (no crash)")


def passing_lanes():
    """Car 2 passes car 1 in the next lane. Boxes overlap while side by side."""
    t = times(8)
    x1, y1 = path(t, (-60, 360), (1, 0), 250)
    x2, y2 = path(t, (-700, 400), (1, 0), 400)
    return (collect(vehicle(1, t, x1, y1, HORIZ), vehicle(2, t, x2, y2, HORIZ)),
            [], 8.0, "one car passes another in the next lane (no crash)")


def hard_brake_alone():
    """One car brakes hard, waits 4 s, drives off. Nobody else nearby."""
    t = times(12)
    x, y = path(t, (-60, 360), (1, 0), brake(t, 300, 2.0, 0.3, t_go=6.0))
    return collect(vehicle(1, t, x, y, HORIZ)), [], 12.0, "one car brakes hard alone (no crash)"


def near_miss():
    """Car 2 brakes hard just as car 1 crosses in front of it, waits about
    1 s and drives on. Car 1 never slows down. Boxes overlap briefly."""
    t = times(8)
    x1, y1 = path(t, (640 - 300 * 3, 360), (1, 0), 300)
    x2, y2 = path(t, (640, 455 + 300 * 2.6), (0, -1), brake(t, 300, 2.6, 0.3, t_go=4.0))
    return (collect(vehicle(1, t, x1, y1, HORIZ), vehicle(2, t, x2, y2, VERT)),
            [], 8.0, "near miss: hard brake, no contact (no crash)")


def traffic_jam():
    """Stop-and-go jam: two cars side by side in neighboring lanes. From a low
    camera their boxes overlap the whole time. They brake hard together,
    sit still for 3.5 s, creep on, and stop again. No crash. (Based on the
    rainy TAD jam video that fooled every threshold setting.)"""
    t = times(14)
    speed = brake(t, 150, 3.0, 0.3, t_go=6.5)
    speed = np.where(t >= 9.0, 150 * np.clip(1 - (t - 9.0) / 0.3, 0, 1), speed)
    x1, y1 = path(t, (200, 360), (1, 0), speed)
    x2, y2 = path(t, (220, 395), (1, 0), speed)
    return (collect(vehicle(1, t, x1, y1, HORIZ), vehicle(2, t, x2, y2, HORIZ)),
            [], 14.0, "stop-and-go traffic jam, cars side by side (no crash)")


def busy_traffic(minutes=10, seed=1):
    """Ten minutes of normal four-lane traffic, two lanes each way, with
    detector jitter. Adjacent lanes overlap. No crashes."""
    rng = np.random.default_rng(seed)
    duration = minutes * 60.0
    lanes = [(300, 1, 300), (340, 1, 240), (400, -1, 330), (440, -1, 270)]  # (y, direction, speed)
    tracks, tid = {}, 1
    for y, d, v in lanes:
        enter = rng.uniform(0, 3)
        while enter < duration:
            trip = (W + 240) / v
            t = enter + np.arange(int(trip * FPS)) * DT
            t = t[t < duration]
            x0 = -120 if d > 0 else W + 120
            x, yy = path(t, (x0, y), (d, 0), v)
            tr = vehicle(tid, t, x, yy, HORIZ, noise=2.0, rng=rng)
            if tr is not None:
                tracks[tid] = tr
            tid += 1
            enter += rng.uniform(1.5, 6.0)
    return tracks, [], duration, f"{minutes} minutes of normal four-lane traffic (no crash)"


SCENARIOS = {
    "t_bone": t_bone,
    "rear_end": rear_end,
    "noisy_t_bone": lambda: t_bone(noise=2.0, seed=3),
    "red_light_queue": red_light_queue,
    "passing_lanes": passing_lanes,
    "hard_brake_alone": hard_brake_alone,
    "near_miss": near_miss,
    "traffic_jam": traffic_jam,
    "busy_traffic": busy_traffic,
}


def export(out_dir="outputs"):
    """Save every scenario as outputs/synthetic_<name>/tracks.csv plus a labels file."""
    labels = []
    for name, make in SCENARIOS.items():
        tracks, crashes, duration, desc = make()
        video = f"synthetic_{name}"
        save_tracks(tracks_to_rows(tracks), Path(out_dir) / video / "tracks.csv",
                    {"video": video, "fps": FPS, "n_frames": int(duration * FPS), "width": W,
                     "height": H, "duration_s": duration, "description": desc, "synthetic": True})
        for c in crashes or [""]:
            labels.append({"video": video, "split": "tune", "crash_time_s": c})
        print(f"  {video:<26} {len(tracks):>4} vehicles  {desc}")
    path = Path(out_dir) / "labels_synthetic.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "split", "crash_time_s"])
        w.writeheader()
        w.writerows(labels)
    print(f"Labels -> {path}")


if __name__ == "__main__":
    export()
