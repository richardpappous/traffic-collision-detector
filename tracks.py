"""tracks.py: vehicle tracks and the measurements your collision rules use.

A *track* is one vehicle followed across many video frames. For each frame
it was seen in, we know its bounding box, and from that we compute where it
is, how fast it moves and which way it's heading.

Speeds are given two ways:
- speed       pixels per second
- speed_rel   vehicle lengths per second (speed divided by the box's
              longer side). Cars far from the camera look small and move
              few pixels, so this unit is fairer across the whole image.
              Rough guide: 0 = stopped, 1-3 = city driving, 5+ = fast.
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SMOOTH_S = 0.3  # seconds of smoothing on velocity (detector boxes jitter)


@dataclass
class Track:
    track_id: int
    cls: str              # 'car', 'truck', 'bus' or 'motorcycle'
    frames: np.ndarray    # frame numbers it was seen in (may skip some)
    t: np.ndarray         # time of each of those frames, seconds
    boxes: np.ndarray     # (N, 4) boxes: x1, y1, x2, y2 in pixels
    centers: np.ndarray   # (N, 2) box centers
    length: np.ndarray    # longer side of the box, pixels (smoothed)
    speed: np.ndarray     # pixels per second (smoothed)
    speed_rel: np.ndarray # vehicle lengths per second (smoothed)
    heading: np.ndarray   # direction of travel, radians (0 = right, pi/2 = down)

    def index_at(self, frame):
        """Index i into this track's arrays for a frame number, or None if
        the vehicle wasn't seen in that frame."""
        i = int(np.searchsorted(self.frames, frame))
        if i < len(self.frames) and self.frames[i] == frame:
            return i
        return None

    def index_at_time(self, t):
        """Index of the first sample at or after time t (seconds), or None
        if the track has ended by then."""
        i = int(np.searchsorted(self.t, t))
        return i if i < len(self.t) else None

    def __len__(self):
        return len(self.frames)

    def __repr__(self):
        return (f"Track(id={self.track_id}, {self.cls}, {len(self)} frames, "
                f"t={self.t[0]:.1f}-{self.t[-1]:.1f} s)")


def smooth(x, k):
    """Moving average over k samples; output is the same length as x."""
    if k <= 1 or len(x) < 2:
        return np.asarray(x, dtype=float).copy()
    pad = k // 2
    xp = np.pad(np.asarray(x, dtype=float), (pad, k - 1 - pad), mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")


def build_track(track_id, cls, frames, t, boxes, fps):
    """Make a Track from raw detections, computing speed and heading."""
    order = np.argsort(frames)
    frames = np.asarray(frames, dtype=int)[order]
    t = np.asarray(t, dtype=float)[order]
    boxes = np.asarray(boxes, dtype=float)[order]

    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    k = max(1, int(round(SMOOTH_S * fps)))
    length = smooth(np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]), k)

    if len(t) >= 2:
        vx = smooth(np.gradient(centers[:, 0], t), k)
        vy = smooth(np.gradient(centers[:, 1], t), k)
    else:
        vx = vy = np.zeros(len(t))
    speed = np.hypot(vx, vy)
    return Track(int(track_id), str(cls), frames, t, boxes, centers, length,
                 speed, speed / np.maximum(length, 1.0), np.arctan2(vy, vx))


def active_tracks(tracks, frame):
    """All (track, i) pairs for vehicles seen in this frame, where i is the
    index into that track's arrays."""
    out = []
    for tr in tracks.values():
        if tr.frames[0] <= frame <= tr.frames[-1]:
            i = tr.index_at(frame)
            if i is not None:
                out.append((tr, i))
    return out


def all_frames(tracks):
    """Sorted list of every frame number in which any vehicle was seen."""
    if not tracks:
        return []
    return sorted(set(np.concatenate([tr.frames for tr in tracks.values()]).tolist()))


# ------------------------------------------------------------------ files

CSV_COLUMNS = ["frame", "time_s", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"]


def save_tracks(rows, csv_path, meta):
    """Write detection rows (dicts with CSV_COLUMNS) and a .meta.json beside them."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    csv_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))


def tracks_to_rows(tracks):
    rows = []
    for tr in tracks.values():
        for f, t, b in zip(tr.frames, tr.t, tr.boxes):
            rows.append({"frame": int(f), "time_s": round(float(t), 4), "track_id": tr.track_id,
                         "cls": tr.cls, "conf": 1.0, "x1": round(float(b[0]), 1),
                         "y1": round(float(b[1]), 1), "x2": round(float(b[2]), 1),
                         "y2": round(float(b[3]), 1)})
    rows.sort(key=lambda r: (r["frame"], r["track_id"]))
    return rows


def load_tracks(csv_path):
    """Read a tracks CSV. Returns (tracks, meta): tracks is {track_id: Track},
    meta has fps, duration_s, width, height and more."""
    csv_path = Path(csv_path)
    meta = json.loads(csv_path.with_suffix(".meta.json").read_text())
    raw = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            d = raw.setdefault(int(r["track_id"]), {"cls": r["cls"], "f": [], "t": [], "b": []})
            d["f"].append(int(r["frame"]))
            d["t"].append(float(r["time_s"]))
            d["b"].append([float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])])
    tracks = {tid: build_track(tid, d["cls"], d["f"], d["t"], d["b"], meta["fps"])
              for tid, d in raw.items()}
    return tracks, meta
