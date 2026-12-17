"""stitch.py: repair broken vehicle tracks before the collision rules run.

Written by an AI assistant (Claude) on Dec 16, 2026; Richard explains it back.

Why this exists: on the real CADP crash clips, the tracker often LOSES a
vehicle right at the moment of impact (crashed cars get boxed together, spin,
or hide behind each other) and then finds it again a moment later under a NEW
id. The collision rules follow one id over time, so a broken track hides both
the sudden slowdown and the "stayed stopped" aftermath. The detector also
sometimes draws two boxes on one car (say, once as "car" and once as "truck").

Two repairs, in this order:

1. remove_duplicates: two tracks that sit almost exactly on top of each other
   (median overlap >= DUP_IOU) for most of the time both are visible are one
   vehicle seen twice. Keep the longer track, drop the other.

2. join_broken: if a track ENDS and a new one STARTS soon after
   (within MAX_GAP_S) close to where the old one was (within MAX_JUMP vehicle
   lengths), about the same size and (if both are moving) in about the same
   direction, it's the same vehicle. Join them under
   the old id, and fill the missing frames in between with boxes that slide
   smoothly from the last old box to the first new one.

Every number here is a guess to tune on the tune clips, like the thresholds
in collision_rules.py.
"""

import numpy as np

from collision_rules import iou
from tracks import build_track

DUP_IOU = 0.7          # boxes this much on top of each other = the same vehicle
DUP_SHARED = 0.5       # ...for at least this fraction of the shorter track's frames
MAX_GAP_S = 1.0        # a lost vehicle may be missing for up to this long
MAX_JUMP = 1.0         # ...and reappear within this many vehicle lengths
MAX_SIZE_RATIO = 2.0   # ...with a box no more than 2x bigger or smaller
MAX_TURN_DEG = 90      # ...and, if both pieces are moving, pointing within 90 degrees
MOVING = 0.5           # speed (vehicle lengths/s) above which a direction means something


def remove_duplicates(tracks, dup_iou=DUP_IOU, dup_shared=DUP_SHARED):
    """Drop tracks that are a second box on a vehicle another track already
    follows. Returns (tracks, notes)."""
    order = sorted(tracks.values(), key=len, reverse=True)   # longest first, so the longer one is kept
    kept, notes = [], []
    for tr in order:
        duplicate_of = None
        for other in kept:
            shared, i, j = np.intersect1d(tr.frames, other.frames, return_indices=True)
            if len(shared) < dup_shared * len(tr):
                continue   # not visible at the same time often enough
            overlaps = [iou(tr.boxes[a], other.boxes[b]) for a, b in zip(i, j)]
            if np.median(overlaps) >= dup_iou:
                duplicate_of = other
                break
        if duplicate_of is None:
            kept.append(tr)
        else:
            notes.append(f"removed {tr.track_id}: double box on {duplicate_of.track_id}")
    return {tr.track_id: tr for tr in kept}, notes


def _end_state(piece):
    """Where a track was last seen and where it would be after dt seconds
    if it kept going: (last frame, last time, last center, last size, velocity)."""
    vel = piece.speed[-1] * np.array([np.cos(piece.heading[-1]), np.sin(piece.heading[-1])])
    return piece.frames[-1], piece.t[-1], piece.centers[-1], piece.length[-1], vel


def join_broken(tracks, fps, max_gap_s=MAX_GAP_S, max_jump=MAX_JUMP, max_size_ratio=MAX_SIZE_RATIO):
    """Join tracks that are one vehicle the tracker lost and found again.
    Returns (tracks, notes)."""
    chains = []   # each chain = one vehicle: {"id", "cls", "pieces": [Track, ...]}
    notes = []
    for tr in sorted(tracks.values(), key=lambda tr: tr.t[0]):   # in order of first appearance
        best, best_dist = None, None
        for chain in chains:
            last = chain["pieces"][-1]
            end_frame, end_t, end_center, end_len, vel = _end_state(last)
            if tr.frames[0] <= end_frame:
                continue                         # the old track hadn't ended yet
            gap = tr.t[0] - end_t
            if gap > max_gap_s:
                continue                         # missing for too long
            ratio = max(tr.length[0], end_len) / max(min(tr.length[0], end_len), 1.0)
            if ratio > max_size_ratio:
                continue                         # too different in size
            if last.speed_rel[-1] > MOVING and tr.speed_rel[0] > MOVING:
                turn = abs((tr.heading[0] - last.heading[-1] + np.pi) % (2 * np.pi) - np.pi)
                if np.degrees(turn) > MAX_TURN_DEG:
                    continue                     # e.g. one car leaves at an edge, another enters there
            # Distance from where it was AND from where it was heading;
            # take the closer one (a crashed car stops, a hidden car keeps going).
            start = tr.centers[0]
            dist = min(np.hypot(*(start - end_center)), np.hypot(*(start - (end_center + vel * gap))))
            if dist > max_jump * max(end_len, tr.length[0]):
                continue                         # reappeared too far away
            if best is None or dist < best_dist:
                best, best_dist = chain, dist
        if best is None:
            chains.append({"id": tr.track_id, "cls": tr.cls, "pieces": [tr]})
        else:
            last = best["pieces"][-1]
            notes.append(f"joined {tr.track_id} onto {best['id']}: missing {tr.t[0] - last.t[-1]:.2f} s, "
                         f"moved {best_dist / max(last.length[-1], 1.0):.2f} lengths")
            best["pieces"].append(tr)

    out = {}
    for chain in chains:
        pieces = chain["pieces"]
        if len(pieces) == 1:
            out[chain["id"]] = pieces[0]
            continue
        frames, t, boxes = [pieces[0].frames], [pieces[0].t], [pieces[0].boxes]
        for prev, nxt in zip(pieces, pieces[1:]):
            # Fill the frames where the vehicle was missing: slide the box in a
            # straight line from its last old position to its first new one.
            missing = np.arange(prev.frames[-1] + 1, nxt.frames[0])
            if len(missing):
                w = ((missing - prev.frames[-1]) / (nxt.frames[0] - prev.frames[-1]))[:, None]
                frames.append(missing)
                t.append(prev.t[-1] + (missing - prev.frames[-1]) / fps)
                boxes.append((1 - w) * prev.boxes[-1] + w * nxt.boxes[0])
            frames.append(nxt.frames)
            t.append(nxt.t)
            boxes.append(nxt.boxes)
        out[chain["id"]] = build_track(chain["id"], chain["cls"], np.concatenate(frames),
                                       np.concatenate(t), np.concatenate(boxes), fps)
    return out, notes


def repair_tracks(tracks, fps):
    """Both repairs. Returns (repaired tracks, notes describing each change)."""
    tracks, notes1 = remove_duplicates(tracks)
    tracks, notes2 = join_broken(tracks, fps)
    return tracks, notes1 + notes2
